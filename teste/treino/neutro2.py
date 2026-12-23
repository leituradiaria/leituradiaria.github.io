# Brasil sem chiado: a fala vem de vozes com «s» limpo e só o timbre passa para as duas vozes escolhidas. Kaggle, só com processador.
import os,urllib.request,torch,soundfile as sf
from huggingface_hub import hf_hub_download as h
from chatterbox.models.s3gen import S3Gen
from chatterbox.vc import ChatterboxVC
torch.set_num_threads(os.cpu_count())
g=S3Gen(); r=g.load_state_dict(torch.load(h('ResembleAI/Chatterbox-Multilingual-pt-br','s3gen_v3.pt'),map_location='cpu'),strict=False)
assert set(r.missing_keys)<={'tokenizer._mel_filters','tokenizer.window'} and not r.unexpected_keys,r
vc=ChatterboxVC(g.to('cpu').eval(),'cpu'); print('modelo pronto',flush=True)
def baixa(r):
    f=f'/tmp/{r}.mp3'
    if not os.path.exists(f): urllib.request.urlretrieve(f'https://leituradiaria.github.io/teste/vozes/{r}.mp3',f)
    return f
for alvo,fontes in (('cl-q-f',('br6-f2','br5-q-f1','br-k-dora')),('cl-q-m',('br6-m1','br5-q-m2','br-k-alex'))):
    for f in fontes: torch.manual_seed(1); y=vc.generate(baixa(f),target_voice_path=baixa(alvo))[0].numpy(); sf.write(f'/kaggle/working/{alvo}-{f}.mp3',y,vc.sr); print(alvo,f,'troca feita',flush=True)
print('ACABOU')