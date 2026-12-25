import re,sys
s=open(sys.argv[1],encoding='utf-8',errors='replace').read(); i=s.find('#include <metal_stdlib>')
if i<0: print('no Metal code in '+sys.argv[1]+': '+s[:300]); sys.exit(1)
j=s.find('\nDONE',i); s=s[i:j if j>0 else None]; k=s.rfind('\n}'); open(sys.argv[2],'w').write(s[:k+2]+'\n')
