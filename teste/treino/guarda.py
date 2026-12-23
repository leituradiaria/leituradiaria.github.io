# Treina no disco do Colab e guarda no Drive só o essencial (60 MB), porque cada ponto completo tem 850 MB.
# guarda.py vigia D   -> corre em segundo plano durante o treino, guarda de 50 em 50 épocas
# guarda.py inicio D  -> escreve /content/inicio.ckpt (parcial do Drive + discriminador da base) e diz quantas épocas já tem
import glob,os,shutil,sys,time,torch
def ultimo():
    u=sorted(glob.glob('/content/treino/lightning_logs/version_*/checkpoints/last.ckpt'),key=os.path.getmtime)
    return u[-1] if u else None
def le(f): return torch.load(f,map_location='cpu',weights_only=False)
def guarda(c,D,feitas):
    p=dict(state_dict={k:v.half() if v.is_floating_point() else v for k,v in c['state_dict'].items() if k.startswith('model_g.')},hyper_parameters=c['hyper_parameters'],epoch=feitas,global_step=0)
    p['pytorch-lightning_version']=c['pytorch-lightning_version']
    torch.save(p,'/content/parcial.ckpt'); shutil.copyfile('/content/parcial.ckpt',D+'/parcial.ckpt'); print('guardado, épocas:',feitas,flush=True)
def junta(p,b):
    d={k:v for k,v in b['state_dict'].items() if k.startswith('model_d.')}
    p['state_dict']={**{k:v.float() if v.is_floating_point() else v for k,v in p['state_dict'].items()},**d}; return p
if __name__=='__main__':
    D=sys.argv[2]; P=D+'/parcial.ckpt'; antes=le(P)['epoch'] if os.path.exists(P) else 0
    if sys.argv[1]=='inicio':
        if antes: torch.save(junta(le(P),le('/content/base.ckpt')),'/content/inicio.ckpt')
        print(antes)
    else:
        feito=0
        while True:
            time.sleep(60); f=ultimo()
            if not f: continue
            try: c=le(f)
            except Exception: continue   # apanhado a meio da escrita: tenta no minuto seguinte
            e=c['epoch']+1
            if e//50>feito//50: guarda(c,D,antes+e); feito=e