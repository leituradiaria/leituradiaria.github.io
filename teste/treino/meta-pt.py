import os,sys
D=sys.argv[1]; S=[l.split('\t') for l in open(D+'/frases-pt.tsv',encoding='utf8').read().strip().split('\n')]
M=[f'{i:04d}.wav|{("mulher","homem")[i%2]}|{x[1]}\n' for i,x in enumerate(S) if os.path.exists(f'{D}/wav/{i:04d}.wav')]
open(D+'/metadata.csv','w',encoding='utf8').writelines(M); print('frases boas',len(M))