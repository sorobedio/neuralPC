"""Generate the notebook's editable vector diagrams using only the standard library."""
from html import escape
import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / 'srcs/notebooks/figures'
BLUE, GREEN, ORANGE, GRAY = '#e8f0ff', '#e5f5ee', '#fff0df', '#f1f3f6'


class Figure:
    def __init__(self, title, subtitle, width=1200, height=680):
        self.parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">
<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>
<rect width="{width}" height="{height}" fill="#ffffff"/>
<style>text {{font-family:Arial,sans-serif;fill:#1c2a40}} .title{{font-size:28px;font-weight:700}} .subtitle{{font-size:16px;fill:#526078}} .label{{font-size:17px;font-weight:600}} .small{{font-size:15px}} .arrow{{fill:none;stroke:#526078;stroke-width:2}}</style>''']
        self.text(36, 44, title, 'title')
        self.text(36, 75, subtitle, 'subtitle')

    def text(self,x,y,text,style='small',anchor='start'):
        self.parts.append(f'<text x="{x}" y="{y}" class="{style}" text-anchor="{anchor}">{escape(text)}</text>')

    def box(self,x,y,w,h,title,detail='',fill=GRAY):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="#c7d2df"/>')
        lines=[title]+detail.split('|') if detail else [title]
        start=y+h/2-11*(len(lines)-1)+6
        for i,line in enumerate(lines): self.text(x+w/2,start+i*23,line,'label' if i==0 else 'small','middle')

    def arrow(self,points, dashed=False):
        dash = ' stroke-dasharray="7 5"' if dashed else ''
        self.parts.append('<polyline class="arrow"'+dash+' points="'+' '.join(f'{x},{y}' for x,y in points)+'"/>')
        (px,py),(x,y)=points[-2:]
        angle=math.atan2(y-py,x-px)
        base=[(x-10*math.cos(angle)+s*4*math.sin(angle),y-10*math.sin(angle)-s*4*math.cos(angle)) for s in (-1,1)]
        vertices=' '.join(f'{a},{b}' for a,b in [(x,y)]+base)
        self.parts.append(f'<polygon points="{vertices}" fill="#526078"/>')

    def save(self,name):
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/name).write_text('\n'.join(self.parts+['</svg>']))


def main():
    f=Figure('π₀: from an observation to an action chunk','Original π₀ • full dimensions shown • the notebook runs the same operations at a smaller size',height=770)
    f.box(35,115,260,70,'RGB cameras','[B, C, 224, 224, 3]',BLUE)
    f.box(335,115,240,70,'Language token IDs','[B, L] · L ≤ 48',BLUE)
    f.box(630,115,235,70,'Robot state q','[B, 32]',GREEN)
    f.box(905,115,260,70,'Noisy actions + time','xₜ: [B, 50, 32] · t: [B]',ORANGE)
    f.arrow([(165,185),(165,215)])
    f.box(35,215,260,100,'Shared SigLIP encoder','14 × 14 patches → 256 tokens|27 vision blocks → projection',BLUE)
    f.arrow([(455,185),(455,215)])
    f.box(335,215,240,100,'Token embedding','Lookup table × √2048|[B, L, 2048]',BLUE)
    f.arrow([(748,185),(748,215)])
    f.box(630,215,235,100,'State projection','32 → 1024|One state token',GREEN)
    f.arrow([(1035,185),(1035,215)])
    f.box(905,215,260,100,'Action + time MLP','32 → 1024; concatenate φ(t)|2048 → 1024 → SiLU → 1024',ORANGE)
    f.arrow([(165,315),(165,345),(305,345),(305,365)])
    f.arrow([(455,315),(455,345),(305,345)])
    f.box(65,365,480,70,'Prefix: images followed by text','[B, C × 256 + L, 2048]',BLUE)
    f.arrow([(748,315),(748,345),(895,345),(895,365)])
    f.arrow([(1035,315),(1035,345),(895,345)])
    f.box(655,365,480,70,'Suffix: state followed by actions','[B, 1 + 50, 1024]',ORANGE)
    f.arrow([(305,435),(305,475)]); f.arrow([(895,435),(895,475)])
    f.box(65,475,1070,90,'18 joint layers: BOTH streams pass from layer to layer',
          'Each layer: separate Q/K/V projections → shared masked attention → split outputs|Separate output projections, residuals and MLPs; see the detailed layer diagram.',GRAY)
    f.text(600,599,'8 query heads × 256 · 1 KV head · prefix width 2048 · suffix width 1024','label','middle')
    f.arrow([(1100,565),(1100,630)])
    f.box(655,630,480,75,'Final RMSNorm → action projection','Keep 50 action tokens → vθ(xₜ, o, t): [B, 50, 32]',ORANGE)
    f.text(65,654,'Training: regress the velocity ε − A.','label')
    f.text(65,681,'Inference: 10 Euler steps, t = 1 → 0.','label')
    f.text(36,742,'The state and action tokens share expert weights, but belong to different attention-mask blocks.','subtitle')
    f.save('architecture.svg')

    f=Figure('One joint layer: both attention outputs are used',
             'Solid arrows: attention / MLP path. Dashed arrows: residual inputs added back to the SAME stream.',
             width=1320,height=1180)
    f.box(90,110,460,65,'Incoming VLM tokens xᵥ','[B, Tᵥ, 2048] · Tᵥ = C × 256 + L',BLUE)
    f.box(770,110,460,65,'Incoming state/action tokens xₐ','[B, Tₐ, 1024] · Tₐ = 1 + H',ORANGE)
    for x,fill,label in [(90,BLUE,'VLM'),(770,ORANGE,'action expert')]:
        center=x+230
        f.arrow([(center,175),(center,215)])
        f.box(x,215,460,80,f'{label}: RMSNorm_attn → Q, K, V',
              'Apply RoPE to Q and K; leave V unchanged|Q: [B, T, 8, 256] · K,V: [B, T, 1, 256]',fill)
        f.arrow([(center,295),(center,350)])
    f.box(270,350,780,65,'Concatenate Qᵥ with Qₐ; Kᵥ with Kₐ; Vᵥ with Vₐ',
          'Concatenate along tokens, not hidden width. Weights remain separate.',GRAY)
    f.arrow([(660,415),(660,450)])
    f.box(270,450,780,85,'ONE masked attention operation',
          'O = softmax(mask(QKᵀ / √256)) V|Flatten heads: O has shape [B, Tᵥ + Tₐ, 2048]',GRAY)
    f.arrow([(660,535),(660,575)])
    f.box(270,575,780,55,'Split O by QUERY-token position',
          'Oᵥ = O[:, :Tᵥ]                         Oₐ = O[:, Tᵥ:]',GRAY)
    for x,fill,label in [(90,BLUE,'VLM'),(770,ORANGE,'action')]:
        center=x+230
        f.arrow([(center,630),(center,675)])
        detail='Oᵥ Wₒ,ᵥ: 2048 → 2048' if x==90 else 'Oₐ Wₒ,ₐ: 2048 → 1024'
        f.box(x,675,460,65,f'{label} output projection',detail,fill)
        f.arrow([(center,740),(center,780)])
        formula='yᵥ = xᵥ + Oᵥ Wₒ,ᵥ' if x==90 else 'yₐ = xₐ + Oₐ Wₒ,ₐ'
        f.box(x,780,460,70,'ADD the original stream input',formula,fill)
        f.arrow([(center,850),(center,890)])
        f.box(x,890,460,65,f'{label}: RMSNorm_ffn → gated GELU MLP',
              'This norm and MLP have their own parameters.',fill)
        f.arrow([(center,955),(center,990)])
        title='Updated VLM stream x′ᵥ' if x==90 else 'Updated state/action stream x′ₐ'
        detail='x′ᵥ = yᵥ + MLP output · width 2048' if x==90 else 'x′ₐ = yₐ + MLP output · width 1024'
        f.box(x,990,460,65,title,detail,fill)
        f.arrow([(center,1055),(center,1085)])
        f.text(center,1108,'Input to the NEXT joint layer','label','middle')
    # First residual: skip the attention path with each stream's original input.
    f.arrow([(90,142),(35,142),(35,815),(90,815)],dashed=True)
    f.text(42,765,'xᵥ','label')
    f.arrow([(1230,142),(1285,142),(1285,815),(1230,815)],dashed=True)
    f.text(1246,765,'xₐ','label')
    # Second residual: skip just the feed-forward branch with y, not x.
    f.arrow([(550,815),(600,815),(600,1023),(550,1023)],dashed=True)
    f.text(610,960,'yᵥ','label')
    f.arrow([(770,815),(720,815),(720,1023),(770,1023)],dashed=True)
    f.text(680,960,'yₐ','label')
    f.text(36,1153,'After the FINAL joint layer, only the action-token rows of x′ₐ go to the velocity head.','subtitle')
    f.save('joint_layer.svg')

    f=Figure('Who can attend to whom?','Rows are queries; columns are keys. The action chunk is bidirectional, not autoregressive.',height=590)
    labels=['Images + text','State','Actions']
    x0,y0,size=230,170,115
    for j,label in enumerate(labels): f.text(x0+j*size+size/2,145,label,'small','middle')
    for i,label in enumerate(labels):
        f.text(205,y0+i*size+size/2+5,label,'label','end')
        for j in range(3):
            allowed=j<=i
            f.box(x0+j*size,y0+i*size,size-5,size-5,'YES' if allowed else '—',fill=[BLUE,GREEN,ORANGE][i] if allowed else '#f7f8fa')
    f.box(660,170,490,90,'Block 0 · images and text','Read all valid prefix tokens.|Never read state or noisy actions.',BLUE)
    f.box(660,290,490,90,'Block 1 · state','Read prefix and state.|Never read noisy actions.',GREEN)
    f.box(660,410,490,90,'Block 2 · action chunk','Read prefix, state and every action token.|All 50 actions are predicted jointly.',ORANGE)
    f.text(36,557,'Padding blocks key columns; outputs at padded query rows are ignored. RoPE counts valid tokens only.','subtitle')
    f.save('attention_mask.svg')

    f=Figure('Flow matching: two equivalent clocks',
             'Straight line below: the training interpolation for one (A, ε) pair. Sampling uses the learned field.',height=520)
    f.box(40,120,245,90,'Noise ε','OpenPI t = 1|Paper τ = 0',ORANGE)
    f.box(475,120,250,90,'Intermediate xₜ','(1 − t) A + t ε|τ = 1 − t',GRAY)
    f.box(915,120,245,90,'Clean actions A','OpenPI t = 0|Paper τ = 1',GREEN)
    f.arrow([(285,165),(475,165)]); f.arrow([(725,165),(915,165)])
    f.text(380,145,'decreasing t','small','middle'); f.text(820,145,'decreasing t','small','middle')
    f.box(40,270,535,110,'OpenPI convention','Target: u = ε − A|Euler: x ← x − vθ / N',BLUE)
    f.box(625,270,535,110,'Paper convention','Target: u = A − ε|Euler: x ← x + vθ / N',GREEN)
    f.text(36,432,'Training time: t = 0.001 + 0.999 Z, where Z ~ Beta(1.5, 1); more weight on noisy inputs.','subtitle')
    f.text(36,475,'Inference does not know A: the learned ODE trajectory need not be this straight training line.','subtitle')
    f.save('flow_matching.svg')

    f=Figure('The training step','One batch → one random interpolation → one model evaluation → one optimizer update',height=540)
    f.box(35,125,235,85,'Prepared batch','images, text, state|normalized clean actions A',BLUE)
    f.arrow([(270,167),(330,167)])
    f.box(330,125,235,85,'Sample ε and t','ε ~ Normal(0, I)|t ~ shifted Beta',ORANGE)
    f.arrow([(565,167),(625,167)])
    f.box(625,125,235,85,'Construct path','xₜ = (1 − t) A + t ε|target = ε − A',ORANGE)
    f.arrow([(860,167),(925,167)])
    f.box(925,125,240,85,'Predict velocity','vθ = Pi0(o, xₜ, t)',GREEN)
    f.arrow([(1045,210),(1045,285),(1045,315)])
    f.box(925,315,240,85,'Mean squared error','mean((vθ − target)²)',GREEN)
    f.arrow([(925,357),(860,357)])
    f.box(625,315,235,85,'Differentiate','nnx.value_and_grad|global-norm clipping',GRAY)
    f.arrow([(625,357),(565,357)])
    f.box(330,315,235,85,'Update parameters','AdamW|warmup + cosine decay',GRAY)
    f.arrow([(330,357),(270,357)])
    f.box(35,315,235,85,'Update EMA','θ̄ ← β θ̄ + (1 − β) θ|save state explicitly',BLUE)
    f.text(36,478,'Train all parameters connected to the action loss; no backbone freezing, text cross-entropy or RL loss.','subtitle')
    f.save('training.svg')
    html='<html><head><title>Pi0 figures</title><style>body{margin:20px;background:#e8edf4}img{display:block;width:100%;max-width:1200px;margin:20px auto;background:white}</style></head><body>'
    html+=''.join(f'<img src="{p.name}" alt="{p.stem}">' for p in sorted(OUT.glob('*.svg')))
    (OUT/'index.html').write_text(html+'</body></html>')


if __name__=='__main__': main()
