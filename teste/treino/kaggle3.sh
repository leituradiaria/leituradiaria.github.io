#!/bin/bash
# Homem (cl-q-m) e mulher (cl-q-f) do Brasil, um modelo e uma placa para cada um, com mais frases do que em kaggle.sh. Kaggle T4 x2. Resultado: /kaggle/working/vozes-{homem,mulher}/voz.onnx
set -eo pipefail
S=https://leituradiaria.github.io/teste/treino; K=/kaggle/working; V="homem mulher"; TREINO=${TREINO:-00:06:30:00}
mkdir -p /tmp/content; [ -e /content ] || ln -s /tmp/content /content; nvidia-smi -L; df -h /content/ $K; cd /content
for x in $V; do mkdir -p $K/vozes-$x; for f in frases3-br.txt letras.py; do wget -qO $K/vozes-$x/$f $S/$f; done; done; wget -qO gera3.py $S/gera3.py
echo "== 1 instalar"
pip install -q uv; apt-get -qq update >/dev/null 2>&1 || true; apt-get -qq install -y build-essential cmake ninja-build >/dev/null
rm -rf p piper1-gpl; git clone -q https://github.com/OHF-Voice/piper1-gpl.git; uv venv -q --system-site-packages --seed p
(cd piper1-gpl; ../p/bin/python -m pip install -q -e '.[train]' 2>&1 | tail -5; PATH=/content/p/bin:$PATH bash build_monotonic_align.sh >/dev/null 2>&1; ../p/bin/python setup.py build_ext --inplace >/dev/null 2>&1)
(cd piper1-gpl; ../p/bin/python -m piper_tts.train fit --help >/dev/null)
uv venv -q --python 3.12 q; uv pip install -q --python q/bin/python --torch-backend=auto torch torchaudio qwen-tts
wget -qO base.ckpt 'https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/pt/pt_BR/faber/medium/epoch%3D1999-step%3D92000.ckpt'
(cd piper1-gpl; ../p/bin/python -m piper_tts.train.export_onnx --checkpoint /content/base.ckpt --output-file /tmp/prova.onnx >/tmp/prova.log 2>&1 || { tail -30 /tmp/prova.log; exit 1; })
p/bin/python -c "import torch,lightning; assert torch.cuda.device_count()==2; print('piper', torch.__version__)"
echo "== 2 frases"; date +%H:%M; PS=""; g=0
for x in $V; do CUDA_VISIBLE_DEVICES=$g q/bin/python gera3.py $K/vozes-$x 3000 $x >$K/gera-$x.log 2>&1 & PS="$PS $!"; g=$((g+1)); done
vivos(){ for y in $PS; do kill -0 $y 2>/dev/null && echo v; done; true; }
while [ -n "$(vivos)" ]; do sleep 120; for x in $V; do grep -hE 'boas|FIM' $K/gera-$x.log | tail -1 || true; done; done
set +e   # daqui para a frente uma voz que falhe não estraga a outra
BOAS=""
for x in $V; do python3 - $K/vozes-$x <<'P' && BOAS="$BOAS $x" || tail -30 $K/gera-$x.log
import os,sys
D=sys.argv[1]; sys.path.insert(0,D); from letras import letras
S=open(D+'/frases3-br.txt',encoding='utf8').read().strip().split('\n')
M=[f'{i:04d}.wav|{letras(s)}\n' for i,s in enumerate(S) if os.path.exists(f'{D}/wav/{i:04d}.wav')]
open(D+'/metadata.csv','w',encoding='utf8').writelines(M); print(D,'frases boas',len(M)); sys.exit(len(M)<1500)
P
done
[ -n "$BOAS" ] || exit 1
echo "== 3 treino:$BOAS"; date +%H:%M; PS=""; g=0
for x in $BOAS; do D=$K/vozes-$x
  (cd piper1-gpl; CUDA_VISIBLE_DEVICES=$g ../p/bin/python -m piper_tts.train fit --data.voice_name leitura-br-$x --data.csv_path $D/metadata.csv --data.audio_dir $D/wav --data.phoneme_type text --data.espeak_voice pt-br --data.cache_dir /content/cache-$x --data.config_path $D/voz.onnx.json --data.batch_size 24 --data.num_workers 2 --data.validation_split 0.03 --data.length_bucketing true --model.sample_rate 22050 --model.num_speakers 1 --model.mos_metric none --model.warmstart_ckpt /content/base.ckpt --trainer.max_epochs 2000 --trainer.max_time $TREINO --trainer.precision 16-mixed --trainer.check_val_every_n_epoch 5 --trainer.enable_progress_bar false --trainer.default_root_dir /content/treino-$x >$D/treino.log 2>&1) & PS="$PS $!"; g=$((g+1)); done
sleep 600; for x in $BOAS; do ls /content/treino-$x/lightning_logs/version_*/checkpoints/ || tail -30 $K/vozes-$x/treino.log; done
while [ -n "$(vivos)" ]; do sleep 300; for x in $BOAS; do echo "$(date +%H:%M) $x $(ls -t /content/treino-$x/lightning_logs/version_*/checkpoints/ 2>/dev/null | head -2 | tr '\n' ' ')"; done; done
echo "== 4 exportar"
for x in $BOAS; do D=$K/vozes-$x
  (cd piper1-gpl; ../p/bin/python -m piper_tts.train.export_onnx --checkpoint "$(ls -t /content/treino-$x/lightning_logs/version_*/checkpoints/last*.ckpt | head -1)" --output-file $D/voz.onnx) || tail -40 $D/treino.log
  (cd $D && tar czf $K/wav-$x.tgz wav metadata.csv && rm -rf wav __pycache__); done
ls -la $K $K/vozes-*; ls $K/vozes-*/voz.onnx && echo "== ACABOU"
