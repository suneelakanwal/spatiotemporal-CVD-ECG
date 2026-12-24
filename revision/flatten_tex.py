"""Write one self-contained .tex: inline \\input files and expand the generated number/text macros."""
import re,sys,os
d,out=sys.argv[1:3]; rd=lambda f: open(os.path.join(d,f if f.endswith('.tex') else f+'.tex'),encoding='utf-8').read()
t=rd('main'); mac={}
for f in('numbers','answers'):
    s=rd(f); i=0
    for m in re.finditer(r'\\newcommand\{\\([A-Za-z]+)\}\{',s):
        k=m.end();n=1
        while n: n+={'{':1,'}':-1}.get(s[k],0) if s[k-1]!='\\' else 0; k+=1
        mac[m[1]]=s[m.end():k-1]
    t=t.replace('\\input{%s}\n'%f,'\\newcommand{\\pend}{{\\color{red}[pending]}}\n' if f=='numbers' and 'pend' in mac else '')
mac.pop('pend',None)
for _ in range(3): t=re.sub(r'\\input\{([^}]*)\}',lambda m:rd(m[1]),t)
for _ in range(4): t=re.sub(r'\\([A-Za-z]+)(\{\})?',lambda m: mac[m[1]] if m[1] in mac else m[0],t)
open(out,'w',encoding='utf-8').write(t); print(len(t))
