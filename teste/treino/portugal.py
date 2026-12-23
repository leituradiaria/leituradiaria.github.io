# Amostras em português de Portugal com o Chatterbox (MIT). Corre no Kaggle, só com processador.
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
T='Naquela manhã, a Helena abriu a janela e sentiu o cheiro do mar. O bilhete ainda estava em cima da mesa, dobrado ao meio. Leu tudo outra vez, muito devagar, e guardou-o no bolso. Depois pegou no casaco, fechou a porta e foi atrás dele.'
n=lambda s:re.sub(r'[^a-z ]','',''.join(c for c in unicodedata.normalize('NFD',s.lower().replace('-',' ')) if not unicodedata.combining(c))).split()
for ref in sys.argv[1:] or ('cl-q-f','cl-q-m','pt-f','pt-m'):
    if not os.path.exists(f'/tmp/{ref}.mp3'): urllib.request.urlretrieve(f'https://leituradiaria.github.io/teste/vozes/{ref}.mp3',f'/tmp/{ref}.mp3')
    for nome,ex,cfg in (('normal',.5,.5),('calma',.35,.3)):
        best=(0,None)
        for s in (1,2,3):
            t=time.time(); torch.manual_seed(s); x=m.generate(T,language_id='pt',audio_prompt_path=f'/tmp/{ref}.mp3',exaggeration=ex,cfg_weight=cfg)[0].numpy()
            g=wh({'raw':librosa.resample(x.astype('float32'),orig_sr=m.sr,target_sr=16000),'sampling_rate':16000},generate_kwargs={'language':'pt','task':'transcribe'})['text']; q=SequenceMatcher(None,n(g),n(T),autojunk=False).ratio()
            print(ref,nome,s,f'{len(x)/m.sr:.1f}s de som em {time.time()-t:.0f}s, texto certo {q:.2f}',g,flush=True)
            if q>best[0]: best=(q,x)
            if q>=.93: break
        sf.write(f'{O}{ref}-{nome}.mp3',best[1],m.sr)
print('ACABOU')