"""Render measured simulation trajectories, classifier inputs and evaluation results."""
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sorter import BINS, scenes, simulate, smooth


OUT = Path('output')
OUT.mkdir(exist_ok=True)
W, H, FPS = 1280, 720, 24
DATA = json.loads(Path('results.json').read_text())
CHOICES = ('良品', '欠けあり')
INK, SKY, PALE, MUTED = '#122739', '#E4EDEF', '#F6F8F8', '#537081'
TEAL, GOLD, AQUA, CORAL = '#006B64', '#B64A22', '#68E6CB', '#FF9C6E'
COLORS = (TEAL, GOLD)
TINT = ('#D1EBE3', '#F9E2D3')
MODE = {'APPROACH':'接近', 'ALIGN':'位置合わせ', 'LIFT':'吸着・持ち上げ', 'TRANSFER':'搬送', 'RETURN':'解放・復帰'}
SCALE = 876
ORIGIN = np.array([418., 588.])


@lru_cache(None)
def font(size, face='jp'):
    if face in ('jp', 'bold'):
        file = next(Path('/System/Library/Fonts').glob('*角*W' + ('6' if face == 'bold' else '3') + '.ttc'), None)
        if file is None:
            file = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    elif face == 'mono':
        file = '/System/Library/Fonts/Menlo.ttc' if Path('/System/Library/Fonts/Menlo.ttc').exists() else 'DejaVuSansMono.ttf'
    else:
        file = '/System/Library/Fonts/Supplemental/Arial Bold.ttf' if Path('/System/Library/Fonts/Supplemental/Arial Bold.ttf').exists() else 'DejaVuSans-Bold.ttf'
    return ImageFont.truetype(str(file), size)


def label(d, xy, text, size=22, color=INK, face='jp', anchor='lm'):
    d.text(xy, str(text), font=font(size,face), fill=color, anchor=anchor)


def xy(v):
    return tuple(np.rint(ORIGIN + np.array([SCALE, -SCALE])*v).astype(int))


def disk(d, center, r, fill, outline=None, width=1):
    x, y = center
    d.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=outline,width=width)


def bench():
    image = Image.new('RGB',(W,H), PALE)
    d = ImageDraw.Draw(image)
    d.rectangle((0,0,1279,87),fill=INK)
    label(d,(37,43),'欠けを見分け、ずれを追う仕分けロボット',30,'white','bold')
    label(d,(1240,45),'PHYSICAL AI    /    2R SIMULATION',18,AQUA,'mono','rm')
    d.rounded_rectangle((28,110,801,630),radius=22,fill=SKY)
    for x in range(68,795,44):
        for y in range(129,623,44):
            disk(d,(x,y),1,'#C1D1D7')
    d.rounded_rectangle((274,130,562,306),radius=16,fill='#CDDBE0',outline='#AEBDC5',width=2)
    for y in (151,172,193,214,235,256,277):
        d.line((286,y,550,y), fill='#BECFD7',width=2)
    label(d,(55,143),'供給台',20,MUTED,'bold')
    label(d,(55,175),'上面図   /   1目盛 50 mm',15,MUTED)
    for j,center in enumerate(BINS):
        x,y=xy(center)
        d.rounded_rectangle((x-89,y-72,x+89,y+68),radius=18,fill=TINT[j],outline=COLORS[j],width=3)
        label(d,(x,y-48),CHOICES[j],21,COLORS[j],'bold','mm')
        disk(d,(x,y),31,None,COLORS[j],2)
        d.line((x-10,y,x+10,y),fill=COLORS[j],width=2)
        d.line((x,y-10,x,y+10),fill=COLORS[j],width=2)
    d.rounded_rectangle((823,110,1251,630),radius=22,fill=INK)
    return image


def render(static, sample, record, frames, ix, case_id, n_done, baseline=False):
    image = static.copy()
    d = ImageDraw.Draw(image)
    t,elbow,tip,part,observed,mode,held,tau,goal=frames[ix]
    j=record['choice']
    tint=(AQUA,CORAL)[j]
    x,y=xy(part)
    x0,y0=xy(sample.start)
    if t >= 1.1:
        disk(d,(x0,y0),28,None,'#8D9EA6',2)
    if ix>0:
        trace=[xy(z[2]) for z in frames[:ix+1]]
        d.line(trace,fill='#038E7E',width=3)
    if t<2.5:
        a,b=xy(observed)
        for sx in (-1,1):
            for sy in (-1,1):
                d.line([(a+sx*42,b+sy*29),(a+sx*42,b+sy*42),(a+sx*29,b+sy*42)],fill=TEAL,width=3)
    sensor=Image.fromarray(sample.image)
    mask=sensor.point(lambda v: 255 if v>98 else 0)
    size=80 if held else 74
    image.paste(sensor.convert('RGB').resize((size,size)),(x-size//2,y-size//2),mask.resize((size,size)))
    p0,p1,p2=tuple(ORIGIN.astype(int)),xy(elbow),xy(tip)
    for a,b,thick in [(p0,p1,45),(p1,p2,36)]:
        d.line([(a[0]+4,a[1]+8),(b[0]+4,b[1]+8)],fill='#A0B5C0',width=thick)
        d.line([a,b],fill=INK,width=thick)
        d.line([a,b],fill='#FBFEFF',width=thick-8)
        d.line([a,b],fill='#BDD3DD',width=5)
    for pt,r in [(p0,33),(p1,26),(p2,15)]:
        disk(d,pt,r,INK)
        disk(d,pt,r-5,'#FBFEFF')
        disk(d,pt,r-11,TEAL if held else '#456078')
    if held:
        disk(d,p2,36,None,TEAL,3)
    d.line((55,590,143,590), fill=INK,width=3)
    for xx in (55,143):
        d.line((xx,583,xx,597),fill=INK,width=3)
    label(d,(99,610),'100 mm',14,INK,'mono','mm')
    label(d,(849,146),'初期カメラ画像',21,'white','bold')
    camera=sensor.convert('RGB').resize((146,146),Image.Resampling.NEAREST)
    image.paste(camera,(850,178))
    label(d,(1020,208),'判定',17,'#C0D6E1')
    label(d,(1020,247),CHOICES[j],31,tint,'bold')
    label(d,(1020,292),f'欠け確率  {record["p"]*100:.1f}%',18,'white')
    d.line((850,348,1224,348),fill='#466074',width=1)
    label(d,(850,379),f'部品  {case_id:02d} / 08',17,'#C0D6E1','bold')
    label(d,(1223,379),f'{t:04.1f} s',17,'#C0D6E1','mono','rm')
    label(d,(850,426),MODE[mode],30,'white','bold')
    shift=float(np.linalg.norm(sample.shift))*1000
    distance=float(np.linalg.norm(tip-part))*1000 if t<2.5 else record['pick_error_mm']
    label(d,(850,482),'供給台のずれ',19,'#D5E4EC')
    label(d,(1224,482),f'{shift*float(smooth((t-1.10)/.45)):.1f} mm',21,'white','mono','rm')
    label(d,(850,525),'吸着時の誤差' if t>=2.5 else '手先から部品中心まで',19,'#D5E4EC')
    label(d,(1224,525),f'{distance:.2f} mm',21,'white','mono','rm')
    ok=int(n_done)+int(t>=5.3 and record['success'])
    label(d,(850,580),'正しく仕分けた部品',19,'#D5E4EC')
    label(d,(1224,580),f'{ok} / 8',25,AQUA,'mono','rm')
    caption='最初に測った位置を目標に固定。部品がずれると吸着範囲を外れます。' if baseline else (
        'カメラが部品の移動を検知し、手先の目標を毎秒20回更新します。' if t<2.5 else
        '手先が部品の中心から6 mm以内に入ると、磁石で吸着したとみなします。' if t<3 else
        '欠けがある部品は右のトレーに運びます。' if t<5.3 and j else
        '良品は左のトレーに運びます。' if t<5.3 else
        '判定と搬送先を照合し、アームを待機位置に戻します。')
    label(d,(42,674),caption,23,INK,'bold')
    label(d,(1240,673),'初期位置のみ' if baseline else '視覚フィードバック',17,GOLD if baseline else TEAL,'bold','rm')
    return image


def make_video():
    modeldata=np.load('model.npz')
    model=tuple(modeldata[name] for name in ('center','scale','weight'))
    demo=list(scenes(2634,8))
    static=bench()
    stream=subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                             '-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast',
                             '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','output/inspection.mp4'],stdin=subprocess.PIPE)
    def send(frame, count=1):
        data=frame.tobytes()
        for _ in range(count):
            stream.stdin.write(data)
    try:
        first=demo[0]
        base_r,base_fr=simulate(first,model,False)
        for ix,step in enumerate(base_fr):
            img=render(static,first,base_r,base_fr,ix,1,0,True)
            if ix==72:
                img.save(OUT/'miss.png')
            send(img)
        total=0
        for j,s in enumerate(demo):
            stat,frames=simulate(s,model)
            assert stat=={key:DATA['demo'][j][key] for key in stat}
            for ix in range(len(frames)):
                img=render(static,s,stat,frames,ix,j+1,total)
                if (j,ix) in [(0,72),(2,98),(4,130)]:
                    img.save(OUT/f'run-{j+1}.png')
                send(img)
            total+=int(stat['success'])
        end=Image.new('RGB',(W,H), INK)
        d=ImageDraw.Draw(end)
        label(d,(68,70),'検証結果　｜　同じ100条件で比較',36,'white','bold')
        label(d,(68,136),'部品の位置ずれは0〜32 mm。正しいトレーの中心から10 mm以内に置けたら成功。',21,'#D5E4EC')
        for idx,(key,title,color) in enumerate([('frozen','初期位置のみ',CORAL),('feedback','視覚フィードバック',AQUA)]):
            y=226+idx*128
            row=DATA[key]
            label(d,(68,y),title,25,'white','bold')
            label(d,(1212,y),f"{row['success']} / 100",34,color,'mono','rm')
            d.rounded_rectangle((68,y+35,1212,y+57),radius=11,fill='#2E485D')
            d.rounded_rectangle((68,y+35,68+round(1144*row['success']/100),y+57),radius=11,fill=color)
        label(d,(68,495),'吸着時の誤差の中央値',20,'#C0D6E1')
        label(d,(68,543),f"{DATA['frozen']['median_mm']:.2f} mm  →  {DATA['feedback']['median_mm']:.2f} mm",34,'white','bold')
        label(d,(680,495),'画像の分類正解数',20,'#C0D6E1')
        label(d,(680,543),f"{sum(np.diag(DATA['confusion']))} / 400",34,'white','bold')
        label(d,(68,661),'平面シミュレーション。実機の滑りや磁力のばらつきは評価対象外です。',18,'#C0D6E1')
        end.save(OUT/'results.png')
        send(end,8*FPS)
    finally:
        stream.stdin.close()
        if stream.wait()!=0:
            raise RuntimeError('ffmpeg did not finish')


if __name__ == '__main__':
    make_video()
