// Colors are authored in display space. A single unlit material produces consistent
// highlights and engraved faces without a shadow atlas or one light per occupied slot.
export const tileVertex = `
attribute vec4 info;
attribute vec4 old;
uniform float now;
varying vec3 tint;
varying vec3 norm;
varying vec2 st;
varying float occupied;
varying float marked;
varying float paired;
void main(){
  float t = smoothstep(0., .38, now - old.w);
  float h = mix(old.z,info.x,t);
  norm=normal;
  st=uv;
  occupied=info.y;
  paired=info.z;
  marked=info.w;
  tint=instanceColor;
  vec3 p=position;
  p.y=(p.y + 0.5)*h;
  gl_Position=projectionMatrix*modelViewMatrix*instanceMatrix*vec4(p,1.);
}`
export const tileFragment = `
varying vec3 norm;
varying vec3 tint;
varying vec2 st;
varying float occupied;
varying float marked;
varying float paired;
void main(){
  vec2 f=min(st,1.-st);
  vec2 dw=max(fwidth(st),vec2(.001));
  float edge=1.-smoothstep(.05,.92,min(f.x/dw.x,f.y/dw.y));
  float rim=1.-smoothstep(.04,.14,min(f.x,f.y));
  float shine=.12*st.y+.05*(1.-st.x);
  vec3 ink=tint;
  if(norm.y>.9){
    ink*=.83+shine;
    ink=mix(ink,vec3(.9,.99,1.),edge*(occupied>.5?.68:.14)+rim*(occupied>.5?.1:.012));
    if(occupied>.5 && dw.x<.06) {
      float glyph=1.-smoothstep(.03,.03+dw.y,abs(st.y-.5)-(paired>.5?.035:0.));
      if(paired>.5) glyph=1.-smoothstep(.019,.019+dw.y,abs(abs(st.y-.5)-.075));
      ink=mix(ink,vec3(.91,1.,1.),glyph*(1.-smoothstep(.135,.135+dw.x,abs(st.x-.5)))*.57);
    }
  } else {
    ink*=(norm.z>.9||norm.x>.9?.42:.61)+.12*st.y;
    ink+=tint*max(0.,st.y-.75)*.43;
    ink+=vec3(.12,.155,.2)*edge*.36;
  }
  if(marked>.5) ink=mix(ink,vec3(1.),max(edge,rim)*.94+.10);
  gl_FragColor=vec4(ink,1.);
}`
export const groundVertex=`
varying vec3 p;
void main(){
  vec4 world=modelMatrix*vec4(position,1.);
  p=world.xyz;
  gl_Position=projectionMatrix*viewMatrix*world;
}`
export const groundFragment=`
varying vec3 p;
uniform float radius;
void main(){
  vec2 grid=p.xz*.5;
  vec2 s=abs(fract(grid-.5)-.5)/fwidth(grid);
  float line=1.-smoothstep(.0,.85,min(s.x,s.y));
  float dotMark=1.-smoothstep(.12,1.36,length(s));
  float fade=1.-smoothstep(radius*.47,radius*1.25,length(p.xz));
  gl_FragColor=vec4(.40,.56,.70,fade*(line*.091+dotMark*.175));
}`
