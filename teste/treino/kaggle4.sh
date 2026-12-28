#!/bin/bash
# Só o homem do Brasil, outra vez: gravações novas e limpas, frases com palavras difíceis, letras iguais às da app. Kaggle T4 x2. Resultado: /kaggle/working/homem4/voz.onnx
set -eo pipefail
S=https://leituradiaria.github.io/teste/treino; K=/kaggle/working; D=$K/homem4; TREINO=${TREINO:-00:08:15:00}
mkdir -p /tmp/content $D; [ -e /content ] || ln -s /tmp/content /content; nvidia-smi -L; df -h /content/ $K; cd /content
for f in frases4-br.tsv homem-ref.wav; do wget -qO $D/$f $S/$f; done; wget -qO gera4.py $S/gera4.py
echo "== 1 instalar"
pip install -q uv; apt-get -qq update >/dev/null 2>&1 || true; apt-get -qq install -y build-essential cmake ninja-build >/dev/null
rm -rf p piper1-gpl; git clone -q https://github.com/OHF-Voice/piper1-gpl.git; uv venv -q --system-site-packages --seed p
(cd piper1-gpl; ../p/bin/python -m pip install -q -e '.[train]' 2>&1 | tail -5; PATH=/content/p/bin:$PATH bash build_monotonic_align.sh >/dev/null 2>&1; ../p/bin/python setup.py build_ext --inplace >/dev/null 2>&1)
(cd piper1-gpl; ../p/bin/python -m piper_tts.train fit --help >/dev/null)
uv venv -q --python 3.12 q; uv pip install -q --python q/bin/python --torch-backend=auto torch torchaudio qwen-tts
wget -qO base.ckpt 'https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/pt/pt_BR/faber/medium/epoch%3D1999-step%3D92000.ckpt'
(cd piper1-gpl; ../p/bin/python -m piper_tts.train.export_onnx --checkpoint /content/base.ckpt --output-file /tmp/prova.onnx >/tmp/prova.log 2>&1 || { tail -30 /tmp/prova.log; exit 1; })
p/bin/python -c "import torch,lightning; assert torch.cuda.device_count()==2; print('piper', torch.__version__)"
echo "== 2 frases"; date +%H:%M
for g in 0 1; do CUDA_VISIBLE_DEVICES=$g q/bin/python gera4.py $D $g 2 >$K/gera-$g.log 2>&1 & done
while [ -n "$(jobs -rp)" ]; do sleep 120; for g in 0 1; do grep -hE 'boas|FIM' $K/gera-$g.log | tail -1 || true; done; done
grep -l FIM $K/gera-0.log $K/gera-1.log || { tail -30 $K/gera-*.log; }
python3 - $D <<'P'
import os,sys
D=sys.argv[1]; L=[l.split('\t') for l in open(D+'/frases4-br.tsv',encoding='utf8').read().strip().split('\n')]
M=[f'{i:04d}.wav|{l}\n' for i,(s,l) in enumerate(L) if os.path.exists(f'{D}/wav/{i:04d}.wav')]
open(D+'/metadata.csv','w',encoding='utf8').writelines(M); print('frases boas',len(M),'de',len(L)); sys.exit(len(M)<1500)
P
echo "== 3 treino"; date +%H:%M
(cd piper1-gpl; CUDA_VISIBLE_DEVICES=0 ../p/bin/python -m piper_tts.train fit --data.voice_name leitura-br-homem --data.csv_path $D/metadata.csv --data.audio_dir $D/wav --data.phoneme_type text --data.espeak_voice pt-br --data.cache_dir /content/cache4 --data.config_path $D/voz.onnx.json --data.batch_size 24 --data.num_workers 2 --data.validation_split 0.03 --data.length_bucketing true --model.sample_rate 22050 --model.num_speakers 1 --model.mos_metric none --model.warmstart_ckpt /content/base.ckpt --trainer.max_epochs 3000 --trainer.max_time $TREINO --trainer.precision 16-mixed --trainer.check_val_every_n_epoch 5 --trainer.enable_progress_bar false --trainer.default_root_dir /content/treino4 >$D/treino.log 2>&1) &
C=/content/treino4/lightning_logs; sleep 600; ls $C/version_*/checkpoints/ || tail -30 $D/treino.log
while [ -n "$(jobs -rp)" ]; do sleep 300; echo "$(date +%H:%M) $(ls -t $C/version_*/checkpoints/ 2>/dev/null | head -2 | tr '\n' ' ')"; done
echo "== 4 exportar"
(cd piper1-gpl; ../p/bin/python -m piper_tts.train.export_onnx --checkpoint "$(ls -t $C/version_*/checkpoints/last*.ckpt | head -1)" --output-file $D/voz.onnx) || tail -40 $D/treino.log
(cd $D && tar czf $K/wav-homem4.tgz wav metadata.csv && rm -rf wav); ls -la $K $D; ls $D/voz.onnx && echo "== ACABOU"
