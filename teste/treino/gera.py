# Gera as frases com as duas vozes, confirma o texto com o Whisper e guarda no Drive. Pode ser interrompido e retomado.
import librosa,os,re,sys,time,unicodedata,torch,soundfile as sf,urllib.request
from difflib import SequenceMatcher
from qwen_tts import Qwen3TTSModel
from transformers import pipeline
D,N=sys.argv[1],int(sys.argv[2]); W=D+'/wav'; os.makedirs(W,exist_ok=True)
B='https://leituradiaria.github.io/teste/'
S=open(D+'/frases.txt',encoding='utf8').read().split('\n')[:N]
R='Naquela manhã, Helena abriu a janela e sentiu o cheiro do mar. O bilhete ainda estava sobre a mesa, dobrado ao meio. Ela leu tudo outra vez, bem devagar, e guardou no bolso. Então pegou o casaco, fechou a porta e foi atrás dele.'
m=Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-0.6B-Base',device_map='cuda:0',dtype=torch.float16 if not torch.cuda.is_bf16_supported() else torch.bfloat16)
wh=pipeline('automatic-speech-recognition','openai/whisper-small',device=0,dtype=torch.float16); P={}
for v,f in (('mulher','cl-q-f'),('homem','cl-q-m')):
    if v not in (sys.argv[3:] or ('mulher','homem')): continue   # uma placa por voz
    urllib.request.urlretrieve(f'{B}vozes/{f}.mp3',f'/tmp/{f}.mp3'); P[v]=m.create_voice_clone_prompt(ref_audio=f'/tmp/{f}.mp3',ref_text=R)
n=lambda s:re.sub(r'[^a-z ]','',''.join(c for c in unicodedata.normalize('NFD',s.lower()) if not unicodedata.combining(c)))
def igual(x,r,s):
    g=wh({'raw':librosa.resample(x.astype('float32'),orig_sr=r,target_sr=16000),'sampling_rate':16000},generate_kwargs={'language':'pt','task':'transcribe'})['text']; return SequenceMatcher(None,n(g).split(),n(s).split(),autojunk=False).ratio()
J=[(i,'mulher' if i%2==0 else 'homem') for i in range(len(S))]
for volta in (1,2):
    for v in P:
        F=[i for i,x in J if x==v and not os.path.exists(f'{W}/{i:04d}.wav')]; F.sort(key=lambda i:len(S[i])); t=time.time(); bons=0
        for a in range(0,len(F),12):
            l=F[a:a+12]; torch.manual_seed(volta*10000+a)
            w,r=m.generate_voice_clone(text=[S[i] for i in l],language=['Portuguese']*len(l),voice_clone_prompt=P[v],max_new_tokens=int(max(len(S[i]) for i in l)*1.6)+40)
            for i,x in zip(l,w):
                c=len(S[i])/(len(x)/r)
                if 8<c<24 and igual(x,r,S[i])>=.88: sf.write(f'{W}/{i:04d}.wav',x,r); bons+=1
            print(v,volta,a+len(l),'/',len(F),'boas',bons,int(time.time()-t),'s',flush=True)
sys.path.insert(0,D); from letras import letras
with open(D+'/metadata.csv','w',encoding='utf8') as o:
    k=0
    for i,v in J:
        if os.path.exists(f'{W}/{i:04d}.wav'): o.write(f'{i:04d}.wav|{v}|{letras(S[i])}\n'); k+=1
print('PRONTO',k,'frases boas de',len(S))
