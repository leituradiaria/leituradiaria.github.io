# Inventa vozes novas (não são de ninguém real) com o Qwen3-TTS VoiceDesign (Apache-2.0); o portugal.py dá-lhes depois o sotaque de Portugal.
import os,time,torch,soundfile as sf
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(os.cpu_count())
m=Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign',device_map='cpu',dtype=torch.float32); print('modelo pronto',flush=True)
T='Naquela manhã, a Helena abriu a janela e sentiu o cheiro do mar. O bilhete ainda estava em cima da mesa, dobrado ao meio. Leu tudo outra vez, muito devagar, e guardou-o no bolso.'
F=' Natural human audiobook narrator speaking European Portuguese from Lisbon, intimate and relaxed, close to the microphone, gentle pauses, no robotic or announcer tone, clean studio recording.'
V={'nova-f1':'Female, about 30 years old, soft and warm velvety voice, medium-low pitch.','nova-f2':'Female, about 40 years old, calm, mature and tender voice, slightly breathy, low pitch.','nova-f3':'Female, about 25 years old, sweet, light and delicate voice, medium pitch, quiet smile.',
'nova-m1':'Male, about 35 years old, soft and warm deep voice, calm and affectionate.','nova-m2':'Male, about 45 years old, mature velvety baritone, slow and reassuring.','nova-m3':'Male, about 28 years old, gentle, smooth and tender voice, medium pitch.'}
for i,(k,d) in enumerate(V.items()):
    for s in range(3):
        t=time.time(); torch.manual_seed(100*i+s); w,r=m.generate_voice_design(text=T,language='Portuguese',instruct=d+F,max_new_tokens=400); x=w[0]; q=len(x)/r
        print(k,s,f'{q:.1f}s de som em {time.time()-t:.0f}s',flush=True)
        if 8<q<22: sf.write(f'/tmp/{k}.mp3',x,r); break
    else: raise SystemExit(k+' falhou')