# Gera as frases de Portugal com o Chatterbox (as duas vozes escolhidas, modo calma) e confirma o texto com o Whisper. Uma placa por voz; retoma onde parou.
import os,re,sys,time,unicodedata,urllib.request,torch,librosa,soundfile as sf
from difflib import SequenceMatcher
from huggingface_hub import hf_hub_download as h
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from chatterbox.models.s3gen import S3Gen
from transformers import pipeline
D,N,v=sys.argv[1],int(sys.argv[2]),sys.argv[3]; W=D+'/wav'; os.makedirs(W,exist_ok=True); M='/tmp/modelo-'+v; os.makedirs(M,exist_ok=True)
S=[l.split('\t') for l in open(D+'/frases-pt.tsv',encoding='utf8').read().strip().split('\n')][:N]
B,P='ResembleAI/chatterbox','ResembleAI/Chatterbox-Multilingual-pt-pt'
for r,f,n in ((B,'ve.pt','ve.pt'),(B,'Cangjie5_TC.json','Cangjie5_TC.json'),(P,'s3gen_v3.pt','s3gen.pt'),(P,'t3_pt_pt.safetensors','pt.safetensors'),(P,'grapheme_mtl_merged_expanded_v1.json','grapheme_mtl_merged_expanded_v1.json')):
    if not os.path.exists(f'{M}/{n}'): os.symlink(h(r,f),f'{M}/{n}')
antes=S3Gen.load_state_dict   # o s3gen_v3 não traz duas tabelas fixas, que o modelo calcula ao arrancar
def carrega(self,d,strict=True):
    r=antes(self,d,strict=False); assert set(r.missing_keys)<={'tokenizer._mel_filters','tokenizer.window'} and not r.unexpected_keys,r; return r
S3Gen.load_state_dict=carrega
m=ChatterboxMultilingualTTS.from_local(M,'cuda',t3_model='pt.safetensors'); wh=pipeline('automatic-speech-recognition','openai/whisper-small',device=0,torch_dtype=torch.float16)
ref=f"/tmp/{v}.mp3"; urllib.request.urlretrieve(f"https://leituradiaria.github.io/teste/vozes/{dict(mulher='cl-q-f',homem='cl-q-m')[v]}.mp3",ref); m.prepare_conditionals(ref,exaggeration=.35)
n=lambda s:re.sub(r'[^a-z ]','',''.join(c for c in unicodedata.normalize('NFD',s.lower().replace('-',' ')) if not unicodedata.combining(c))).split()
bons=0; t=time.time(); J=[i for i in range(len(S)) if i%2==(v=='homem') and not os.path.exists(f'{W}/{i:04d}.wav')]
for k,i in enumerate(J):
    for s in (1,2):
        torch.manual_seed(s*10000+i); x=librosa.effects.trim(m.generate(S[i][0],language_id='pt',exaggeration=.35,cfg_weight=.3)[0].cpu().numpy(),top_db=40)[0]; c=len(S[i][0])/(len(x)/m.sr)
        if not 8<c<24: continue
        g=wh({'raw':librosa.resample(x.astype('float32'),orig_sr=m.sr,target_sr=16000),'sampling_rate':16000},generate_kwargs={'language':'pt','task':'transcribe'})['text']
        if SequenceMatcher(None,n(g),n(S[i][0]),autojunk=False).ratio()>=.88: sf.write(f'{W}/{i:04d}.wav',x,m.sr); bons+=1; break
    if k%10==9: print(v,k+1,'/',len(J),'boas',bons,int(time.time()-t),'s',flush=True)
print('FIM',v,bons)