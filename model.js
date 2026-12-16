function makeBrain(buf,voc){
const D=288,H=768,L=6,N=6,S=48,V=voc.v.length,MAX=250,F=new Float32Array(buf,0,voc.nf),I=new Int8Array(buf,voc.nf*4);
let fp=0,ip=0;const f=n=>F.subarray(fp,fp+=n),ra=f(L*D),rf=f(L*D),rn=f(D),mat=(r,c)=>({r,c,s:f(r),w:I.subarray(ip,ip+=r*c)});
const emb=mat(V,D),lay=[];for(let l=0;l<L;l++)lay.push({q:mat(D,D),k:mat(D,D),v:mat(D,D),o:mat(D,D),a:mat(H,D),b:mat(D,H),c:mat(H,D)});
const mul=(m,x,o)=>{const{r,c,s,w}=m;for(let i=0,p=0;i<r;i++){let a=0,b=0,d=0,e=0;for(let j=0;j<c;j+=4,p+=4){a+=w[p]*x[j];b+=w[p+1]*x[j+1];d+=w[p+2]*x[j+2];e+=w[p+3]*x[j+3]}o[i]=(a+b+d+e)*s[i]}return o};
const rms=(x,g,at)=>{let s=0;for(let i=0;i<D;i++)s+=x[i]*x[i];s=1/Math.sqrt(s/D+1e-5);const o=new Float32Array(D);for(let i=0;i<D;i++)o[i]=x[i]*s*g[at+i];return o};
const soft=a=>{let m=-1e9,s=0;for(const x of a)if(x>m)m=x;for(let i=0;i<a.length;i++)s+=a[i]=Math.exp(a[i]-m);for(let i=0;i<a.length;i++)a[i]/=s;return a};
const K=[],W=[];for(let l=0;l<L;l++){K.push(new Float32Array(MAX*D));W.push(new Float32Array(MAX*D))}
const rot=(v,pos)=>{for(let i=0;i<D;i+=2){const t=pos*Math.pow(1e4,-(i%S)/S),c=Math.cos(t),s=Math.sin(t),a=v[i],b=v[i+1];v[i]=a*c-b*s;v[i+1]=a*s+b*c}};
const head=x=>mul(emb,rms(x,rn,0),new Float32Array(V));
// one token through all layers; att[l][h] = weights over earlier tokens
function step(id,pos,lens){const x=new Float32Array(D);for(let i=0;i<D;i++)x[i]=emb.w[id*D+i]*emb.s[id];const att=[],lenses=[];
 for(let l=0;l<L;l++){const y=lay[l],n=rms(x,ra,l*D),q=mul(y.q,n,new Float32Array(D)),k=mul(y.k,n,new Float32Array(D)),v=mul(y.v,n,new Float32Array(D));rot(q,pos);rot(k,pos);K[l].set(k,pos*D);W[l].set(v,pos*D);
  const o=new Float32Array(D),hs=[];for(let h=0;h<N;h++){const a=new Float32Array(pos+1),z=h*S;for(let t=0;t<=pos;t++){let s=0;const b=t*D+z;for(let i=0;i<S;i++)s+=q[z+i]*K[l][b+i];a[t]=s/Math.sqrt(S)}soft(a);hs.push(a);for(let t=0;t<=pos;t++){const b=t*D+z,g=a[t];for(let i=0;i<S;i++)o[z+i]+=g*W[l][b+i]}}
  att.push(hs);const p=mul(y.o,o,new Float32Array(D));for(let i=0;i<D;i++)x[i]+=p[i];
  const m=rms(x,rf,l*D),a=mul(y.a,m,new Float32Array(H)),c=mul(y.c,m,new Float32Array(H));for(let i=0;i<H;i++)a[i]=a[i]/(1+Math.exp(-a[i]))*c[i];const r=mul(y.b,a,new Float32Array(D));for(let i=0;i<D;i++)x[i]+=r[i];
  if(lens)lenses.push(soft(head(x)))}
 return{att,lenses,logits:head(x)}}
const ix=new Map(voc.v.map((s,i)=>[s,i]).slice(259)),raw=i=>i<3?'':i<259?String.fromCharCode(i-3):voc.v[i];
function encode(text){let t=[];for(const c of ' '+text){const i=ix.get(c);if(i!=null)t.push(i);else for(const b of new TextEncoder().encode(c))t.push(b+3)}
 for(;;){let b=-1e10,at=-1,id;for(let i=0;i<t.length-1;i++){const j=ix.get(raw(t[i])+raw(t[i+1]));if(j!=null&&voc.s[j]>b){b=voc.s[j];at=i;id=j}}if(at<0)break;t.splice(at,2,id)}return[1,...t]}
const top=(p,k)=>{const r=[];for(let i=3;i<p.length;i++){if(r.length<k||p[i]>r[r.length-1][1]){r.push([i,p[i]]);r.sort((a,b)=>b[1]-a[1]);if(r.length>k)r.pop()}}return r};
const cos=(a,b)=>{let s=0,x=0,y=0;for(let i=0;i<D;i++){const u=emb.w[a*D+i],v=emb.w[b*D+i];s+=u*v;x+=u*u;y+=v*v}return s/Math.sqrt(x*y)};
const near=(id,k)=>{const r=new Float32Array(V);for(let i=259;i<V;i++)r[i]=i===id?-1:cos(id,i);return top(r,k)};
const vec=id=>Array.from(emb.w.subarray(id*D,id*D+D),x=>x*emb.s[id]);
return{step,encode,raw,top,near,soft,vec,ix,realId:i=>voc.id[i],V,MAX}}
