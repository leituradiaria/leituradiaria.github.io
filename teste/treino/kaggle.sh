#!/bin/bash
# Treina as duas vozes no Kaggle (T4 x2), sem Drive. Resultado: /kaggle/working/vozes/voz.onnx e voz.onnx.json
set -eo pipefail
S=https://leituradiaria.github.io/teste/treino; L=${LINGUA:-br}   # LINGUA=pt: vozes de Portugal (Chatterbox em vez do Qwen, fonemas em vez de letras)
D=/kaggle/working/vozes; mkdir -p $D /tmp/content; [ -e /content ] || ln -s /tmp/content /content
nvidia-smi -L; df -h /content/ $D
for f in frases.txt letras.py frases-pt.tsv; do wget -qO $D/$f $S/$f; done
for f in gera.py gera-pt.py meta-pt.py guarda.py; do wget -qO /content/$f $S/$f; done
echo "== 1 instalar"; cd /content
pip install -q uv
if [ ! -f p/ok ]; then
  apt-get -qq update >/dev/null 2>&1 || true; apt-get -qq install -y build-essential cmake ninja-build >/dev/null
  rm -rf p piper1-gpl; git clone -q https://github.com/OHF-Voice/piper1-gpl.git
  uv venv -q --system-site-packages --seed p
  (cd piper1-gpl; ../p/bin/python -m pip install -q -e '.[train]' 2>&1 | tail -5; PATH=/content/p/bin:$PATH bash build_monotonic_align.sh >/dev/null 2>&1; ../p/bin/python setup.py build_ext --inplace >/dev/null 2>&1)
  (cd piper1-gpl; ../p/bin/python -m piper_tts.train fit --help >/dev/null); touch p/ok
fi
[ -f base.ckpt ] || { wget -qO base.part 'https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/pt/pt_BR/faber/medium/epoch%3D1999-step%3D92000.ckpt' && mv base.part base.ckpt; }
# ambiente isolado: o torchvision do Kaggle não bate com o torch que o qwen-tts traz
if [ $L = pt ] && [ ! -f q/ok ]; then rm -rf q; uv venv -q --python 3.11 q; uv pip install -q --python q/bin/python 'setuptools<81' wheel git+https://github.com/resemble-ai/chatterbox.git; touch q/ok; fi
[ -f q/ok ] || { rm -rf q; uv venv -q --python 3.12 q && uv pip install -q --python q/bin/python --torch-backend=auto torch torchaudio qwen-tts && touch q/ok; }
echo "== provas rápidas, antes das horas de trabalho"
G=gera.py; M="from qwen_tts import Qwen3TTSModel"; if [ $L = pt ]; then G=gera-pt.py; M="from chatterbox.mtl_tts import ChatterboxMultilingualTTS"; fi
q/bin/python -c "import torch,transformers; $M; from transformers import pipeline; assert torch.cuda.is_available(); print('fala', torch.__version__, transformers.__version__, torch.ones(2).cuda().sum().item())"
p/bin/python -c "import torch,lightning; assert torch.cuda.is_available(); print('piper', torch.__version__, torch.ones(2).cuda().sum().item())"
(cd piper1-gpl; ../p/bin/python -m piper_tts.train.export_onnx --checkpoint /content/base.ckpt --output-file /tmp/prova.onnx >/tmp/prova.log 2>&1 || { tail -30 /tmp/prova.log; exit 1; }); ls -la /tmp/prova.onnx
echo "== 2 frases"
# frases de uma corrida anterior, juntas como entrada do bloco de notas
A=$(find /kaggle/input -name pronto 2>/dev/null | head -1 || true); if [ -n "$A" ]; then cp -r "${A%/*}"/. $D/; rm -f $D/*.log $D/voz.onnx.json; echo "reaproveitadas de $A"; fi
if [ ! -f $D/pronto ]; then
  CUDA_VISIBLE_DEVICES=0 q/bin/python $G $D 1200 mulher >$D/mulher.log 2>&1 & a=$!
  CUDA_VISIBLE_DEVICES=1 q/bin/python $G $D 1200 homem >$D/homem.log 2>&1 & b=$!
  while kill -0 $a 2>/dev/null || kill -0 $b 2>/dev/null; do sleep 120; grep -hE 'boas' $D/mulher.log | tail -1 || true; grep -hE 'boas' $D/homem.log | tail -1 || true; done
  wait $a || { tail -30 $D/mulher.log; exit 1; }; wait $b || { tail -30 $D/homem.log; exit 1; }
  if [ $L = pt ]; then python3 meta-pt.py $D; fi
  touch $D/pronto
fi
wc -l $D/metadata.csv; [ $(wc -l <$D/metadata.csv) -gt 900 ]
echo "== 3 treino"
export CUDA_VISIBLE_DEVICES=0
p/bin/python guarda.py vigia $D >$D/guarda.log 2>&1 & v=$!
cd piper1-gpl
../p/bin/python -m piper_tts.train fit --data.voice_name leitura --data.csv_path $D/metadata.csv --data.audio_dir $D/wav --data.phoneme_type text --data.espeak_voice pt-br --data.cache_dir /content/cache --data.config_path $D/voz.onnx.json --data.batch_size 24 --data.num_workers 2 --data.validation_split 0.03 --data.length_bucketing true --model.sample_rate 22050 --model.num_speakers 2 --model.mos_metric none --model.warmstart_ckpt /content/base.ckpt --trainer.max_epochs ${EPOCAS:-200} --trainer.precision 16-mixed --trainer.check_val_every_n_epoch 5 --trainer.enable_progress_bar false --trainer.default_root_dir /content/treino >$D/treino.log 2>&1 & t=$!
while kill -0 $t 2>/dev/null; do sleep 300; date +%H:%M; ls -t /content/treino/lightning_logs/version_*/checkpoints/ 2>/dev/null | head -2 || true; done
wait $t || { tail -40 $D/treino.log; exit 1; }
kill $v || true
echo "== 4 exportar"
../p/bin/python -m piper_tts.train.export_onnx --checkpoint "$(ls -t /content/treino/lightning_logs/version_*/checkpoints/last*.ckpt | head -1)" --output-file $D/voz.onnx
cd $D && tar czf /kaggle/working/wav.tgz wav metadata.csv && rm -rf wav __pycache__   # um só ficheiro: os 1200 wav soltos atrapalham a página
ls -la $D /kaggle/working; echo "== ACABOU"