# Mesmas vozes do Brasil com sotaque de Portugal a sério. Copiar a voz brasileira traz restos do sotaque («bilhetchi»); aqui comparam-se duas saídas. Kaggle, só com processador.
import os,re,sys,time,unicodedata,urllib.request,torch,librosa,soundfile as sf
from difflib import SequenceMatcher
from huggingface_hub import hf_hub_download as h
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from transformers import pipeline
O,M='/kaggle/working/','/tmp/modelo'; os.makedirs(M,exist_ok=True); torch.set_num_threads(os.cpu_count())
B,P='ResembleAI/chatterbox','ResembleAI/Chatterbox-Multilingual-pt-pt'
for r,f,n in ((B,'ve.pt','ve.pt'),(B,'Cangjie5_TC.json','Cangjie5_TC.json'),(P,'s3gen_v3.pt','s3gen.pt'),(P,'t3_pt_pt.safetensors','pt.safetensors'),(P,'grapheme_mtl_merged_expanded_v1.json','grapheme_mtl_merged_expanded_v1.json')):
    if not os.path.exists(f'{M}/{n}'): os.symlink(h(r,f),f'{M}/{n}')
# o s3gen_v3 não traz estas duas tabelas fixas (o modelo calcula-as ao arrancar); qualquer outra falta continua a ser erro
from chatterbox.models.s3gen import S3Gen
antes=S3Gen.load_state_dict
def carrega(self,d,strict=True):
    r=antes(self,d,strict=False); assert set(r.missing_keys)<={'tokenizer._mel_filters','tokenizer.window'} and not r.unexpected_keys,r; return r
S3Gen.load_state_dict=carrega
m=ChatterboxMultilingualTTS.from_local(M,'cpu',t3_model='pt.safetensors'); print('modelo pronto',flush=True)
wh=pipeline('automatic-speech-recognition','openai/whisper-small',device='cpu')
from chatterbox.vc import ChatterboxVC
vc=ChatterboxVC(m.s3gen,'cpu')
T='Naquela noite, a Teresa esteve muito tempo à janela, a sentir o vento frio. De repente, bateram três vezes à porta. — Tens a certeza de que é para mim? — perguntou ela, baixinho. Os dois bilhetes estavam em cima da mesa, e a tia já não dizia nada.'
n=lambda s:re.sub(r'[^a-z ]','',''.join(c for c in unicodedata.normalize('NFD',s.lower().replace('-',' ')) if not unicodedata.combining(c))).split()
def baixa(r):
    f=f'/tmp/{r}.mp3'
    if not os.path.exists(f): urllib.request.urlretrieve(f'https://leituradiaria.github.io/teste/vozes/{r}.mp3',f)
    return f
def fala(ref,nome,cfg):
    best=(0,None)
    for s in (1,2,3):
        t=time.time(); torch.manual_seed(s); x=m.generate(T,language_id='pt',audio_prompt_path=baixa(ref),exaggeration=.35,cfg_weight=cfg)[0].numpy()
        g=wh({'raw':librosa.resample(x.astype('float32'),orig_sr=m.sr,target_sr=16000),'sampling_rate':16000},generate_kwargs={'language':'pt','task':'transcribe'})['text']; q=SequenceMatcher(None,n(g),n(T),autojunk=False).ratio()
        print(ref,nome,s,f'{len(x)/m.sr:.1f}s de som em {time.time()-t:.0f}s, texto certo {q:.2f}',g,flush=True)
        if q>best[0]: best=(q,x)
        if q>=.93: break
    return best[1]
for alvo,base in (('cl-q-f','pt-f'),('cl-q-m','pt-m')):
    # A: fala de uma voz portuguesa (sotaque certo), depois só o timbre passa para a voz escolhida
    x=fala(base,'base',.3); sf.write(f'{O}{base}-base.mp3',x,m.sr); sf.write('/tmp/b.wav',x,m.sr)
    y=vc.generate('/tmp/b.wav',target_voice_path=baixa(alvo))[0].numpy(); sf.write(f'{O}{alvo}-troca.mp3',y,vc.sr); print(alvo,'troca feita',flush=True)
    # B: a voz escolhida, com o modelo a copiar o mínimo do sotaque dela
    sf.write(f'{O}{alvo}-direta.mp3',fala(alvo,'direta',0.),m.sr)
print('ACABOU')