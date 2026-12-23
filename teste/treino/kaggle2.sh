#!/bin/bash
# Duas línguas numa só sessão do Kaggle (T4 x2): grava com as duas placas, depois treina uma língua em cada placa. PEDIDOS="pt:2000:7800 es:1500:5400" TREINO=00:05:30:00
set -eo pipefail
S=https://leituradiaria.github.io/teste/treino; K=/kaggle/working; PEDIDOS=${PEDIDOS:-"pt:2000:7800 es:1500:5400"}; TREINO=${TREINO:-00:05:30:00}
C=https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main
base(){ case $1 in en) echo $C/en/en_US/ljspeech/medium/lj-med_1000.ckpt;; *) echo "$C/pt/pt_BR/faber/medium/epoch%3D1999-step%3D92000.ckpt";; esac; }
mkdir -p /tmp/content; [ -e /content ] || ln -s /tmp/content /content; nvidia-smi -L; df -h /content/ $K; cd /content
LS=""; for p in $PEDIDOS; do l=${p%%:*}; LS="$LS $l"; mkdir -p $K/vozes-$l; wget -qO $K/vozes-$l/frases.tsv $S/frases2-$l.tsv; done
wget -qO gera2.py $S/gera2.py
echo "== 1 instalar"
pip install -q uv; apt-get -qq update >/dev/null 2>&1 || true; apt-get -qq install -y build-essential cmake ninja-build >/dev/null
rm -rf p piper1-gpl; git clone -q https://github.com/OHF-Voice/piper1-gpl.git; uv venv -q --system-site-packages --seed p
(cd piper1-gpl; ../p/bin/python -m pip install -q -e '.[train]' 2>&1 | tail -5; PATH=/content/p/bin:$PATH bash build_monotonic_align.sh >/dev/null 2>&1; ../p/bin/python setup.py build_ext --inplace >/dev/null 2>&1)
(cd piper1-gpl; ../p/bin/python -m piper_tts.train fit --help >/dev/null)
uv venv -q --python 3.11 q; uv pip install -q --python q/bin/python 'setuptools<81' wheel git+https://github.com/resemble-ai/chatterbox.git
for l in $LS; do wget -qO base-$l.ckpt "$(base $l)"; ls -la base-$l.ckpt; (cd piper1-gpl; ../p/bin/python -m piper_tts.train.export_onnx --checkpoint /content/base-$l.ckpt --output-file /tmp/prova.onnx >/tmp/prova.log 2>&1 || { tail -30 /tmp/prova.log; exit 1; }); done
p/bin/python -c "import torch,lightning; assert torch.cuda.device_count()==2; print('piper', torch.__version__)"
echo "== 2 frases"; date +%H:%M
CUDA_VISIBLE_DEVICES=0 q/bin/python gera2.py mulher $PEDIDOS >$K/mulher.log 2>&1 & a=$!
CUDA_VISIBLE_DEVICES=1 q/bin/python gera2.py homem $PEDIDOS >$K/homem.log 2>&1 & b=$!
while kill -0 $a 2>/dev/null || kill -0 $b 2>/dev/null; do sleep 180; grep -hE 'boas|FIM' $K/mulher.log | tail -1 || true; grep -hE 'boas|FIM' $K/homem.log | tail -1 || true; done
wait $a || { tail -30 $K/mulher.log; exit 1; }; wait $b || { tail -30 $K/homem.log; exit 1; }
for l in $LS; do python3 - $K/vozes-$l <<'P'
import os,sys
D=sys.argv[1]; S=[l.split('\t') for l in open(D+'/frases.tsv',encoding='utf8').read().strip().split('\n')]
M=[f'{i:04d}.wav|{("mulher","homem")[i%2]}|{x[1]}\n' for i,x in enumerate(S) if os.path.exists(f'{D}/wav/{i:04d}.wav')]
open(D+'/metadata.csv','w',encoding='utf8').writelines(M); print(D,'frases boas',len(M)); assert len(M)>700
P
done
set +e   # daqui para a frente uma língua que falhe não estraga a outra
echo "== 3 treino"; date +%H:%M; g=0; PS=""
for l in $LS; do D=$K/vozes-$l
  (cd piper1-gpl; CUDA_VISIBLE_DEVICES=$g ../p/bin/python -m piper_tts.train fit --data.voice_name leitura-$l --data.csv_path $D/metadata.csv --data.audio_dir $D/wav --data.phoneme_type text --data.espeak_voice pt-br --data.cache_dir /content/cache-$l --data.config_path $D/voz.onnx.json --data.batch_size 24 --data.num_workers 2 --data.validation_split 0.03 --data.length_bucketing true --model.sample_rate 22050 --model.num_speakers 2 --model.mos_metric none --model.warmstart_ckpt /content/base-$l.ckpt --trainer.max_epochs 2000 --trainer.max_time $TREINO --trainer.precision 16-mixed --trainer.check_val_every_n_epoch 5 --trainer.enable_progress_bar false --trainer.default_root_dir /content/treino-$l >$D/treino.log 2>&1) & PS="$PS $!"; g=$((g+1)); done
sleep 600; for l in $LS; do ls /content/treino-$l/lightning_logs/version_*/checkpoints/ || tail -30 $K/vozes-$l/treino.log; done
while [ -n "$(for x in $PS; do kill -0 $x 2>/dev/null && echo v; done)" ]; do sleep 600; for l in $LS; do echo "$(date +%H:%M) $l $(ls -t /content/treino-$l/lightning_logs/version_*/checkpoints/ 2>/dev/null | head -2 | tr '\n' ' ')"; done; done
echo "== 4 exportar"
for l in $LS; do D=$K/vozes-$l; c=$(ls -t /content/treino-$l/lightning_logs/version_*/checkpoints/last*.ckpt | head -1)
  (cd piper1-gpl; ../p/bin/python -m piper_tts.train.export_onnx --checkpoint "$c" --output-file $D/voz-$l.onnx) || tail -40 $D/treino.log
  (cd $D && tar czf $K/wav-$l.tgz wav metadata.csv && rm -rf wav); done
ls -la $K $K/vozes-*; echo "== ACABOU"