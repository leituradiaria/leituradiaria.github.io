# Homem do Brasil, gravações novas a partir da referência limpa (homem-ref.wav, «Homem novo 1»). gera5.py pasta parte partes
import librosa,os,re,sys,time,unicodedata,torch,numpy as np,soundfile as sf
from difflib import SequenceMatcher
from qwen_tts import Qwen3TTSModel
from transformers import pipeline
D,K,Q=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); W=D+'/wav'; os.makedirs(W,exist_ok=True)
L=[l.split('\t') for l in open(D+'/frases5-br.tsv',encoding='utf8').read().strip('\n').split('\n')]; S=[l[0] for l in L]; ALVO=[l[2] for l in L]
R='Feche os olhos e escute só a minha voz. A noite está só começando, e esta história é só para nós dois. Ela se aproximou devagar, sorriu, e disse no ouvido dele: fica mais um pouco. Lá fora chovia, mas naquele quarto ninguém tinha pressa.'
m=Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-0.6B-Base',device_map='cuda:0',dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
wh=pipeline('automatic-speech-recognition','openai/whisper-large-v3-turbo',device=0,dtype=torch.float16); P=m.create_voice_clone_prompt(ref_audio=D+'/homem-ref.wav',ref_text=R)
NUM=r'\b(um|uma|dois|duas|tres|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|treze|quatorze|catorze|quinze|dez[ea]\w+|vinte|\w+enta|cem|cento|\w+centos|mil|por cento)\b' # o Whisper escreve os números em algarismos: não contam
n=lambda s:re.sub(NUM,'',re.sub(r'[^a-z ]','',''.join(c for c in unicodedata.normalize('NFD',s.lower().replace('-',' ')) if not unicodedata.combining(c))))
def igual(x,r,s,alvo): # frase quase igual e, nas difíceis, a palavra difícil certa letra a letra
    g=wh({'raw':librosa.resample(x.astype('float32'),orig_sr=r,target_sr=16000),'sampling_rate':16000},generate_kwargs={'language':'pt','task':'transcribe'})['text']; return 0 if alvo and ''.join(n(alvo).split()) not in ''.join(n(g).split()) else SequenceMatcher(None,''.join(n(g).split()),''.join(n(s).split()),autojunk=False).ratio()
def travou(x,r): # silêncio de mais de 0,8 s no meio da frase
    h=int(r*.02); e=np.sqrt((x[:len(x)//h*h].reshape(-1,h)**2).mean(1)); o=np.where(e>np.percentile(e,90)*.04)[0]; return len(o)<2 or np.diff(o).max()>40
for volta in (1,2,3):
    F=[i for i in range(K,len(S),Q) if not os.path.exists(f'{W}/{i:04d}.wav')]; F.sort(key=lambda i:len(S[i])); t=time.time(); bons=0
    for a in range(0,len(F),12):
        l=F[a:a+12]; torch.manual_seed(volta*10000+a)
        w,r=m.generate_voice_clone(text=[S[i] for i in l],language=['Portuguese']*len(l),voice_clone_prompt=P,max_new_tokens=int(max(len(S[i]) for i in l)*1.6)+40)
        for i,x in zip(l,w):
            c=len(S[i])/(len(x)/r)
            if (7 if len(S[i])>40 else 4)<c<24 and not travou(x,r) and igual(x,r,S[i],ALVO[i])>=.95: sf.write(f'{W}/{i:04d}.wav',x,r); bons+=1
        print(K,volta,a+len(l),'/',len(F),'boas',bons,int(time.time()-t),'s',flush=True)
print('FIM',K,len(os.listdir(W)))
