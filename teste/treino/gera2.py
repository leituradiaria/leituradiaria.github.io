# Grava as frases de treino com o Chatterbox (MIT). gera2.py mulher|homem pt:2000:7200 es:1500:5400  (língua:frases:segundos no máximo). Uma placa por voz.
import gc,os,re,sys,time,unicodedata,urllib.request,torch,librosa,soundfile as sf
from difflib import SequenceMatcher
from huggingface_hub import hf_hub_download as h
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from chatterbox.models.s3gen import S3Gen
from chatterbox.vc import ChatterboxVC
from transformers import pipeline
B='ResembleAI/chatterbox'; v=sys.argv[1]; alvo=dict(mulher='cl-q-f',homem='cl-q-m')[v]
# pt: fala uma voz portuguesa e só o timbre passa para a voz escolhida; es e en: a voz escolhida fala diretamente
L=dict(pt=('ResembleAI/Chatterbox-Multilingual-pt-pt','t3_pt_pt.safetensors','portuguese',.3,dict(mulher='pt-f',homem='pt-m')[v]),
       es=('ResembleAI/Chatterbox-Multilingual-es-es','t3_es_es.safetensors','spanish',0.,alvo),en=(B,'t3_mtl23ls_v3.safetensors','english',0.,alvo))
antes=S3Gen.load_state_dict   # o s3gen_v3 não traz duas tabelas fixas, que o modelo calcula ao arrancar
def carrega(self,d,strict=True):
    r=antes(self,d,strict=False); assert set(r.missing_keys)<={'tokenizer._mel_filters','tokenizer.window'} and not r.unexpected_keys,r; return r
S3Gen.load_state_dict=carrega
def baixa(r):
    f=f'/tmp/{v}-{r}.mp3'
    if not os.path.exists(f): urllib.request.urlretrieve(f'https://leituradiaria.github.io/teste/vozes/{r}.mp3',f)
    return f
n=lambda s:re.sub(r'[^a-z ]','',''.join(c for c in unicodedata.normalize('NFD',s.lower().replace('-',' ')) if not unicodedata.combining(c))).split()
wh=pipeline('automatic-speech-recognition','openai/whisper-small',device=0,torch_dtype=torch.float16)
for pedido in sys.argv[2:]:
    l,N,T=pedido.split(':'); repo,t3,nome,cfg,ref=L[l]; D='/kaggle/working/vozes-'+l; W=D+'/wav'; os.makedirs(W,exist_ok=True); M=f'/tmp/m-{v}-{l}'; os.makedirs(M,exist_ok=True)
    S=[x.split('\t')[0] for x in open(D+'/frases.tsv',encoding='utf8').read().strip().split('\n')][:int(N)]
    for r,f,a in ((B,'ve.pt','ve.pt'),(B,'Cangjie5_TC.json','Cangjie5_TC.json'),(repo,'s3gen_v3.pt','s3gen.pt'),(repo,t3,'t3.safetensors'),(repo,'grapheme_mtl_merged_expanded_v1.json','grapheme_mtl_merged_expanded_v1.json')):
        if not os.path.exists(f'{M}/{a}'): os.symlink(h(r,f),f'{M}/{a}')
    m=ChatterboxMultilingualTTS.from_local(M,'cuda',t3_model='t3.safetensors'); m.prepare_conditionals(baixa(ref),exaggeration=.35); vc=None
    if ref!=alvo: vc=ChatterboxVC(m.s3gen,'cuda'); vc.set_target_voice(baixa(alvo))
    bons=0; t=time.time(); J=[i for i in range(len(S)) if i%2==(v=='homem')]
    for k,i in enumerate(J):
        if time.time()-t>int(T): print(v,l,'tempo esgotado',flush=True); break
        for s in (1,2):
            torch.manual_seed(s*10000+i); x=m.generate(S[i],language_id=l,exaggeration=.35,cfg_weight=cfg)[0].cpu().numpy()
            if vc: f=f'/tmp/{v}.wav'; sf.write(f,x,m.sr); x=vc.generate(f)[0].cpu().numpy()
            x=librosa.effects.trim(x,top_db=40)[0]; c=len(S[i])/(len(x)/m.sr)
            if not 8<c<24: continue
            g=wh({'raw':librosa.resample(x.astype('float32'),orig_sr=m.sr,target_sr=16000),'sampling_rate':16000},generate_kwargs={'language':nome,'task':'transcribe'})['text']
            if SequenceMatcher(None,n(g),n(S[i]),autojunk=False).ratio()>=.88: sf.write(f'{W}/{i:04d}.wav',x,m.sr); bons+=1; break
        if k%10==9: print(v,l,k+1,'/',len(J),'boas',bons,int(time.time()-t),'s',flush=True)
    print('FIM',v,l,bons,flush=True); del m,vc; gc.collect(); torch.cuda.empty_cache()