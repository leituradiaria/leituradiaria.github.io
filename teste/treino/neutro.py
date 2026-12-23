# Amostras com as duas vozes escolhidas: Brasil sem sotaque regional, inglês e espanhol. Chatterbox (MIT), Kaggle, só com processador.
import gc,os,re,time,unicodedata,urllib.request,numpy as np,torch,librosa,soundfile as sf
from difflib import SequenceMatcher
from huggingface_hub import hf_hub_download as h
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from chatterbox.models.s3gen import S3Gen
from transformers import pipeline
O='/kaggle/working/'; torch.set_num_threads(os.cpu_count()); B='ResembleAI/chatterbox'
antes=S3Gen.load_state_dict   # o s3gen_v3 não traz duas tabelas fixas, que o modelo calcula ao arrancar
def carrega(self,d,strict=True):
    r=antes(self,d,strict=False); assert set(r.missing_keys)<={'tokenizer._mel_filters','tokenizer.window'} and not r.unexpected_keys,r; return r
S3Gen.load_state_dict=carrega
def modelo(repo,t3):
    M='/tmp/m-'+t3; os.makedirs(M,exist_ok=True)
    for r,f,n in ((B,'ve.pt','ve.pt'),(B,'Cangjie5_TC.json','Cangjie5_TC.json'),(repo,'s3gen_v3.pt','s3gen.pt'),(repo,t3,'t3.safetensors'),(repo,'grapheme_mtl_merged_expanded_v1.json','grapheme_mtl_merged_expanded_v1.json')):
        if not os.path.exists(f'{M}/{n}'): os.symlink(h(r,f),f'{M}/{n}')
    return ChatterboxMultilingualTTS.from_local(M,'cpu',t3_model='t3.safetensors')
def esse(x,r):
    """Parte do som do «s» que é [s] e não «ch»: perto de 1 = sem chiado."""
    x=librosa.resample(x.astype('float32'),orig_sr=r,target_sr=22050); S=np.abs(librosa.stft(x,n_fft=512,hop_length=128))**2; q=librosa.fft_frequencies(sr=22050,n_fft=512)
    t=S[q>100].sum(0)+1e-12; P=S[:,(S[q>2200].sum(0)/t>.8)&(t>np.percentile(t,99)*1e-3)].sum(1); a,b=P[(q>2200)&(q<4700)].sum(),P[(q>=4700)&(q<10000)].sum(); return b/(a+b+1e-12)
n=lambda s:re.sub(r'[^a-z ]','',''.join(c for c in unicodedata.normalize('NFD',s.lower().replace('-',' ')) if not unicodedata.combining(c))).split()
wh=pipeline('automatic-speech-recognition','openai/whisper-small',device='cpu')
BR='Naquela manhã, Helena abriu as janelas e sentiu o cheiro do mar. Os dois bilhetes ainda estavam sobre a mesa, dobrados ao meio. Ela leu tudo mais uma vez, bem devagar, e guardou no bolso. Depois pegou o casaco, fechou as portas e foi atrás dos amigos.'
EN='That morning, Helen opened the window and smelled the sea. The note was still on the table, folded in half. She read it all once more, very slowly, and put it in her pocket. Then she took her coat, closed the door and went after him.'
ES='Aquella mañana, Elena abrió la ventana y sintió el olor del mar. La nota seguía sobre la mesa, doblada por la mitad. Lo leyó todo otra vez, muy despacio, y la guardó en el bolsillo. Luego cogió el abrigo, cerró la puerta y salió tras él.'
# cfg 0: o modelo copia menos o sotaque da gravação de referência
for repo,t3,lng,w,T,modos in (('ResembleAI/Chatterbox-Multilingual-pt-br','t3_pt_br.safetensors','pt','portuguese',BR,(('neutra1',.3),('neutra2',0.))),(B,'t3_mtl23ls_v3.safetensors','en','english',EN,(('ingles',0.),)),('ResembleAI/Chatterbox-Multilingual-es-es','t3_es_es.safetensors','es','spanish',ES,(('espanhol',0.),))):
    m=modelo(repo,t3); print('modelo',t3,flush=True)
    for ref in ('cl-q-f','cl-q-m'):
        f=f'/tmp/{ref}.mp3'
        if not os.path.exists(f): urllib.request.urlretrieve(f'https://leituradiaria.github.io/teste/vozes/{ref}.mp3',f)
        for nome,cfg in modos:
            best=(-1,None)
            for s in (1,2,3):
                t=time.time(); torch.manual_seed(s); x=m.generate(T,language_id=lng,audio_prompt_path=f,exaggeration=.35,cfg_weight=cfg)[0].numpy()
                g=wh({'raw':librosa.resample(x.astype('float32'),orig_sr=m.sr,target_sr=16000),'sampling_rate':16000},generate_kwargs={'language':w,'task':'transcribe'})['text']; q=SequenceMatcher(None,n(g),n(T),autojunk=False).ratio(); e=esse(x,m.sr)
                print(ref,nome,s,f'{len(x)/m.sr:.1f}s de som em {time.time()-t:.0f}s, texto certo {q:.2f}, s limpo {e:.2f}',g,flush=True)
                p=min(q,.93)*10+(e if lng=='pt' else 0)
                if p>best[0]: best=(p,x)
                if q>=.93 and (lng!='pt' or s==2): break
            sf.write(f'{O}{ref}-{nome}.mp3',best[1],m.sr)
    del m; gc.collect()
print('ACABOU')