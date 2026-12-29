"""Top-down inspection and feedback control for a two-link sorting robot.

The camera and arm are simulated. Only the simulator and evaluator have access
to the true part class. The controller observes a grey image and a tool pose.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


L1, L2 = 0.33, 0.29
DT = 1 / 120
HOME = np.array([0., .235])
BINS = np.array([[-.272, .275], [.272, .275]])
GRID_Y, GRID_X = np.mgrid[-40:41, -40:41]
RADIUS = np.hypot(GRID_X, GRID_Y)
ANGLE = np.arctan2(GRID_Y, GRID_X)
ANNULUS = (RADIUS > 21) & (RADIUS <= 28)
SECTORS = ((ANGLE[ANNULUS] + np.pi) * (24 / (2 * np.pi))).astype(int) % 24
SECTOR_AREA = np.bincount(SECTORS, minlength=24)


def photograph(rng, chipped):
    """A backlit annulus with varied diameter, contrast, scratches and orientation."""
    radius = rng.uniform(28.8, 31.3)
    hole = rng.uniform(10.5, 14.0)
    part = (RADIUS < radius) & (RADIUS > hole)
    yaw = rng.uniform(-np.pi, np.pi)
    if chipped:
        cut = np.hypot(GRID_X - np.cos(yaw) * radius, GRID_Y - np.sin(yaw) * radius)
        part &= cut > rng.uniform(7.0, 13.2)
    surface = 187 + 37 * np.cos(ANGLE * 2 + yaw) + rng.uniform(-15, 15)
    scratch = np.abs(GRID_X * np.sin(yaw) - GRID_Y * np.cos(yaw) + 5) < .65
    surface[scratch] -= rng.uniform(25, 88)
    raw = np.where(part, surface, rng.uniform(21, 46))
    return np.clip(raw + rng.normal(0, 10, raw.shape), 0, 255).astype(np.uint8)


def features(image):
    occupancy = np.bincount(SECTORS, weights=image[ANNULUS] > 100, minlength=24) / SECTOR_AREA
    pair = (occupancy + np.roll(occupancy, 1)) / 2
    return np.array([occupancy.min(), pair.min(), occupancy.mean(), occupancy.std()])


def make_cases(seed, count):
    rng = np.random.default_rng(seed)
    classes = np.arange(count) % 2
    rng.shuffle(classes)
    images = [photograph(rng, y) for y in classes]
    return images, classes


def train():
    images, y = make_cases(173, 1200)
    x = np.array([features(image) for image in images])
    center = x.mean(0)
    scale = x.std(0).clip(min=1e-6)
    x = np.column_stack(((x - center) / scale, np.ones(len(x))))
    w = np.zeros(x.shape[1])
    for _ in range(500):
        p = 1 / (1 + np.exp(-x @ w))
        w -= .2 * (x.T @ (p - y) / len(x) + 0.001 * w)
    return center, scale, w


def infer(model, image):
    center, scale, w = model
    z = (features(image) - center) / scale
    return float(1 / (1 + np.exp(-(w[:-1] @ z + w[-1]))))


def ik(point):
    x, y = point
    elbow = np.arccos(np.clip((x*x + y*y - L1**2 - L2**2) / (2*L1*L2), -1, 1))
    shoulder = np.arctan2(y, x) - np.arctan2(L2*np.sin(elbow), L1+L2*np.cos(elbow))
    return np.array([shoulder, elbow])


def position(q):
    elbow = L1 * np.array([np.cos(q[0]), np.sin(q[0])])
    tip = elbow + L2 * np.array([np.cos(q.sum()), np.sin(q.sum())])
    return elbow, tip


def integrate(q, dq, goal):
    # Horizontal two-link arm with uniform rods and a magnetic tool at the tip.
    a, b = .62, .43
    mass = np.array([a, b])
    inertia = mass * np.array([L1, L2])**2 / 12
    coupling = b*L1*L2/2
    m22 = inertia[1] + b*(L2/2)**2
    m12 = m22 + coupling*np.cos(q[1])
    m11 = inertia[0] + a*(L1/2)**2 + b*L1**2 + m22 + 2*coupling*np.cos(q[1])
    matrix = np.array([[m11, m12], [m12, m22]])
    h = coupling*np.sin(q[1])
    bias = np.array([-h*dq[1]*(2*dq[0]+dq[1]), h*dq[0]**2])
    accel = 144*(ik(goal)-q) - 24*dq
    tau = np.clip(matrix @ accel + bias + .065*dq, -6., 6.)
    ddq = np.linalg.solve(matrix, tau - bias - .065*dq)
    dq = dq + DT*ddq
    return q + DT*dq, dq, tau


def smooth(u):
    u = np.clip(u, 0., 1.)
    return (10 - 15*u + 6*u*u) * u**3


@dataclass
class Sample:
    image: np.ndarray
    truth: int
    start: np.ndarray
    shift: np.ndarray
    phase: float


def scenes(seed, count):
    rng = np.random.default_rng(seed)
    photos, labels = make_cases(seed + 1, count)
    for image, y in zip(photos, labels):
        theta = rng.uniform(0, 2*np.pi)
        yield Sample(image, int(y), rng.uniform([-.06, .402], [.06, .449]),
                     rng.uniform(.009, .032)*np.array([np.cos(theta), np.sin(theta)]), rng.random())


def simulate(sample, model, feedback=True):
    prob = infer(model, sample.image)
    bin_id = int(prob >= .5)
    q, dq = ik(HOME), np.zeros(2)
    part = sample.start.copy()
    observed = part.copy()
    held = picked = released = False
    error_at_pick = None
    last_observed = observed.copy()
    frames, peak = [], 0.
    for k in range(7 * 120):
        t = k*DT
        if t < 2.5:
            part = sample.start + sample.shift * smooth((t-1.10)/.45)
            if k % 6 == 0 and (feedback or k == 0):
                noise = .0005*np.array([np.cos(4*t+sample.phase), np.sin(3*t+sample.phase)])
                observed = part + noise
                last_observed = observed.copy()
            goal = HOME + (observed-HOME)*smooth((t-.35)/1.35)
            mode = 'APPROACH' if t < 1.85 else 'ALIGN'
        elif t < 5.3:
            goal = last_observed + (BINS[bin_id]-last_observed)*smooth((t-2.9)/1.65)
            mode = 'LIFT' if t < 2.9 else 'TRANSFER'
        else:
            goal = BINS[bin_id] + (HOME-BINS[bin_id])*smooth((t-5.55)/1.05)
            mode = 'RETURN'
        q, dq, tau = integrate(q, dq, goal)
        elbow, tip = position(q)
        peak = max(peak, float(max(abs(tau))))
        if k == 300:
            error_at_pick = float(np.linalg.norm(part-tip))
            picked = held = error_at_pick < .006
            offset = part - tip
        if held:
            part = tip + offset
        if k == 636:
            held = False
            released = picked and np.linalg.norm(part-BINS[bin_id]) < .010
        if k % 5 == 0:
            frames.append((t, elbow, tip, part, observed, mode, held, tau, goal))
    return dict(p=prob, choice=bin_id, pick=bool(picked), success=bool(released and bin_id == sample.truth),
                pick_error_mm=round(1000*error_at_pick, 3), peak_nm=round(peak, 3)), frames


def experiment():
    model = train()
    np.savez('model.npz', center=model[0], scale=model[1], weight=model[2])
    images, labels = make_cases(3201, 400)
    pred = np.array([infer(model, x) >= .5 for x in images], int)
    cm = np.bincount(labels*2 + pred, minlength=4).reshape(2, 2)
    # Use matched conditions for both controllers, including a steady feeder.
    trials = list(scenes(2397, 100))
    for i, sample in enumerate(trials):
        if i < 20:
            sample.shift[:] = 0.
        elif i < 40:
            sample.shift *= .25
    out = {'confusion': cm.tolist(), 'accuracy': float(np.mean(pred == labels))}
    for key, feedback in [('frozen', False), ('feedback', True)]:
        rows = [simulate(s, model, feedback)[0] for s in trials]
        errors = [r['pick_error_mm'] for r in rows]
        out[key] = dict(n=len(rows), picked=sum(r['pick'] for r in rows), success=sum(r['success'] for r in rows),
                        by_shift=[sum(r['success'] for r in rows[start:stop]) for start,stop in [(0,20),(20,40),(40,100)]],
                        median_mm=round(float(np.median(errors)), 3), p95_mm=round(float(np.percentile(errors, 95)), 3),
                        max_torque_Nm=max(r['peak_nm'] for r in rows))
    demo = list(scenes(2634, 8))
    out['demo'] = [dict(**simulate(s, model)[0], truth=s.truth, displacement_mm=round(float(np.linalg.norm(s.shift)*1000), 2)) for s in demo]
    Path('results.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    experiment()
