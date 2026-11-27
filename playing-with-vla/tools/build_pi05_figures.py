"""Diagrams for pi0.5: changed inputs, adaptive residuals, masks and training."""
from build_figures import Figure, BLUE, GREEN, ORANGE, GRAY

f = Figure('π₀.₅: state moves into the prefix; time moves into adaptive norms',
           'The SigLIP encoder and two-expert attention structure are retained.', width=1280, height=900)
f.box(35,115,270,80,'RGB cameras','Same SigLIP → patch tokens',BLUE)
f.box(345,115,390,80,'Task text + normalized real state','Discretize state → decimal text → tokenizer',GREEN)
f.box(785,115,220,80,'Noisy action chunk','[B, H, D]',ORANGE)
f.box(1035,115,210,80,'Flow time t','[B]',GREEN)
f.arrow([(170,195),(170,245)])
f.arrow([(540,195),(540,245)])
f.box(35,245,700,80,'VLM prefix: images + task + tokenized state','[B, C × 256 + L, 2048] · default text capacity L = 200',BLUE)
f.arrow([(895,195),(895,245)])
f.box(785,245,220,80,'Action projection','[B, H, 1024] · no state token',ORANGE)
f.arrow([(1140,195),(1140,245)])
f.box(1035,245,210,80,'φ(t) → time MLP','Linear → SiLU|Linear → SiLU',GREEN)
f.arrow([(385,325),(385,400)])
f.arrow([(895,325),(895,400)])
f.box(35,400,970,170,'18 joint layers: update BOTH streams',
      'Separate Q/K/V → one masked attention → split by query rows|VLM: ordinary RMSNorm + ordinary residuals|Action: adaptive RMSNorm + time-dependent residual gates|Both updated streams enter the next layer.',GRAY)
f.arrow([(1140,325),(1140,485),(1005,485)])
f.text(1120,385,'condition c(t)','small','end')
f.arrow([(895,570),(895,630)])
f.box(625,630,380,80,'Final adaptive RMSNorm','Use scale and shift; discard its gate',ORANGE)
f.arrow([(1140,485),(1140,670),(1005,670)])
f.arrow([(815,710),(815,760)])
f.box(625,760,380,70,'Linear velocity head','[B, H, D] → Euler sampling',ORANGE)
f.text(35,650,'Only H action rows feed the velocity head.','label')
f.text(35,688,'State is already in the prefix KV cache.','small')
f.text(35,726,'Changing raw state requires rebuilding its text tokens.','small')
f.text(35,860,'The shared attention outputs are split and used by their respective experts; there is no token routing decision.','subtitle')
f.save('pi05_architecture.svg')

f = Figure('Adaptive RMSNorm and two gated residuals',
           'Action-expert detail: c(t) is shared across layers; every adaptive norm has its own learned projection.',
           width=1280,height=1040)
f.box(60,115,630,65,'Incoming action hidden tokens x','[B, H, dₐ]',ORANGE)
f.arrow([(375,180),(375,225)])
f.box(60,225,630,100,'Adaptive attention norm',
      'R(x) = x / √(mean(x²) + ε)|z = (1 + s_attn) R(x) + b_attn',ORANGE)
f.box(810,115,410,65,'Time condition c(t)','[B, dₐ]',GREEN)
f.arrow([(1015,180),(1015,225)])
f.box(810,225,410,100,'Separate projection for this norm',
      '[s_attn, b_attn, g_attn] = c W + b|Broadcast [B, 1, dₐ] over H tokens',GREEN)
f.arrow([(810,275),(690,275)])
f.arrow([(375,325),(375,365)])
f.box(60,365,630,100,'Project Q/K/V → joint attention → action slice',
      'RoPE rotates Q and K; prefix supplies its own K/V|Project the action output slice with Wₒ',BLUE)
f.arrow([(375,465),(375,510)])
f.box(60,510,630,70,'First residual: y = x + g_attn ⊙ attention_update',
      'The gate is learned and unconstrained; no sigmoid.',ORANGE)
f.arrow([(1015,325),(1015,545),(690,545)],dashed=True)
f.arrow([(60,147),(25,147),(25,545),(60,545)],dashed=True)
f.arrow([(375,580),(375,635)])
f.box(60,635,630,100,'Adaptive FFN norm, then gated GELU MLP',
      'z = (1 + s_ffn) R(y) + b_ffn|Separate FFN norm weights; same condition c(t)',ORANGE)
f.box(810,635,410,100,'Separate FFN modulation projection',
      '[s_ffn, b_ffn, g_ffn] = c W_ffn + b_ffn|Not the attention norm’s weights',GREEN)
f.arrow([(810,685),(690,685)])
f.arrow([(1220,147),(1250,147),(1250,685),(1220,685)])
f.arrow([(375,735),(375,790)])
f.box(60,790,630,70,'Second residual: x′ = y + g_ffn ⊙ MLP(z)',
      'Updated action stream enters the next joint layer.',ORANGE)
f.arrow([(1015,735),(1015,825),(690,825)],dashed=True)
f.arrow([(60,565),(40,565),(40,825),(60,825)],dashed=True)
f.text(60,918,'Zero initialization: s = b = g = 0, so each action block initially returns x unchanged.','label')
f.text(60,956,'The final adaptive norm has scale/shift but no residual update; its gate output is unused.','small')
f.text(60,992,'Dashed arrows: residual input or multiplicative gate. Solid arrows: hidden-value or conditioning path.','small')
f.save('pi05_adaptive.svg')

f = Figure('Two masks: released action policy and paper-level token supervision',
           'Rows are queries; columns are keys. P = image/task/state prefix, R = discrete response, A = noisy actions.',
           width=1280,height=690)
f.text(300,130,'Released low-level policy','label','middle')
f.text(910,130,'Paper response + action layout','label','middle')
for x,labels in [(175,['P','A']), (745,['P','R','A'])]:
 for j,label in enumerate(labels): f.text(x+j*125+55,182,label,'label','middle')
 for i,label in enumerate(labels): f.text(x-25,255+i*100,label,'label','end')
 for i,row in enumerate(labels):
  for j,col in enumerate(labels):
   allowed = col=='P' or row==col
   text = 'causal' if row==col=='R' else ('YES' if allowed else '—')
   fill = GREEN if allowed else GRAY
   f.box(x+j*125,210+i*100,110,85,text,fill=fill)
f.text(60,550,'P cannot read A or R. A reads P and all A, but never discrete action targets R.','label')
f.text(60,590,'The token-loss helper uses P+R; the flow-loss helper uses P+A. They share model parameters.','small')
f.text(60,630,'Separate passes make target isolation explicit; they do not reproduce an unspecified packed training sequence.','small')
f.save('pi05_masks.svg')

f = Figure('π₀.₅ training recipe and hierarchical inference',
           'The paper’s full recipe is broader than the released OpenPI flow-policy training path.',width=1280,height=780)
f.box(50,115,510,110,'1. Discrete pretraining',
      'Images + text/state → causal output tokens|Text, boxes, subtasks, FAST action codes|Cross-entropy only · paper: 280k steps',BLUE)
f.box(720,115,510,110,'2. Post-training',
      'Retain token supervision; add the action expert|CE + α × flow loss · paper: α = 10|Paper: 80k additional steps',ORANGE)
f.arrow([(560,170),(720,170)])
f.box(50,300,1180,95,'This notebook implements the losses and trainable neural paths',
      'Default: OpenPI-compatible flow loss. Extra teaching path: teacher-forced CE and combined loss.|Synthetic labels show mechanics; real text/FAST codecs and the data mixture belong to the data adapter.',GRAY)
f.box(50,470,510,85,'High-level inference: the shared VLM','Scene + task → autoregressive subtask text',BLUE)
f.box(720,470,510,85,'Low-level inference: action expert','Scene + selected subtask + state → action chunk',ORANGE)
f.arrow([(560,512),(720,512)])
f.text(640,457,'re-tokenize subtask','small','middle')
f.text(50,625,'π(A, subtask | o, task) = π(A | o, subtask) × π(subtask | o, task)','label')
f.text(50,675,'Use the decoded subtask as the low-level prompt and rebuild the prefix cache.','small')
f.text(50,720,'Greedy token decoding and 10-step flow sampling are implemented; no robot/environment is included.','small')
f.save('pi05_recipe.svg')
