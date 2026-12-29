import { Component, useLayoutEffect, useMemo, useRef, useState, type ComponentRef, type ReactNode } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei/core/OrbitControls'
import { Box, Grid2X2, Minus, Plus, RotateCcw, X } from 'lucide-react'
import * as T from 'three'
import { groundFragment, groundVertex } from './material'
import './playground-map.css'

type Props={prompt:number; generated:number; limit:number; run:number; active:boolean}
type View='iso'|'top'|'in'|'out'
type Point={layer:number; position:number}
type BoardProps=Props & {
  group:number
  selected?:number
  hover:(index?:number)=>void
  pick:(index:number)=>void
}

const rows=30, columns=32
const width=columns*1.28+3*.46
const spacing=5.92
const depth=spacing*6-.92
const x=(col:number)=>col*1.28+Math.floor(col/8)*.46+.64-width/2
const z=(row:number)=>depth/2-row-Math.floor(row/5)*.92-.5
const cyan='#59e4f4', violet='#b696ff'
const now=()=>performance.now()/1000

// Position strips distinguish the prompt and answer within one tile.
// A partially filled tile keeps its unused positions graphite.
const vertex=`
attribute vec4 fill;
varying vec4 state;
varying vec3 face;
varying vec2 st;
varying float stripe;
void main(){
  state=fill;
  face=normal;
  st=uv;
  stripe=position.x/1.17+.5;
  gl_Position=projectionMatrix*modelViewMatrix*instanceMatrix*vec4(position,1.);
}`
const fragment=`
varying vec4 state;
varying vec3 face;
varying vec2 st;
varying float stripe;
uniform float flash;
void main(){
  float x=clamp(stripe,.001,.999);
  float ink=1.-step(state.y,x);
  vec3 shade=mix(vec3(.35,.894,.957),vec3(.714,.588,1.),step(state.x,x));
  vec3 base=mix(vec3(.20,.268,.339),shade,ink);
  vec2 edge=min(st,1.-st)/max(fwidth(st),vec2(.001));
  float rim=1.-smoothstep(.0,1.2,min(edge.x,edge.y));
  if(face.y>.9){
    base*=.84+.16*st.y+.055*(1.-st.x);
    base+=rim*(.09+ink*.11);
    base+=state.w*ink*(flash*.35+.055);
  }else{
    base*=(face.z>.5||face.x>.5?.36:.60)+.14*st.y;
    base+=rim*.046;
  }
  if(state.z>.5) base=mix(base,vec3(.96,.99,1.),.2+rim*.77);
  gl_FragColor=vec4(base,1.);
}`

function Camera({action}:{action:{view:View}}) {
  const {camera,size,invalidate}=useThree()
  const ref=useRef<ComponentRef<typeof OrbitControls>>(null)
  const prev=useRef<typeof action|null>(null)
  useLayoutEffect(()=>{
    const controls=ref.current
    if(!controls)return
    const op=action.view
    const resize=action===prev.current
    prev.current=action
    if(!resize && (op==='in'||op==='out')){
      camera.zoom=T.MathUtils.clamp(camera.zoom*(op==='in'?1.25:.8),1,180)
    }else{
      if(!resize) {
        controls.target.set(0,0,0)
        if(op==='top')camera.position.set(0,100,.001)
        else camera.position.set(-52,64,84)
      }
      camera.lookAt(controls.target)
      camera.updateMatrixWorld()
      const extents=new T.Box3(new T.Vector3(-width/2,-1.4,-depth/2),new T.Vector3(width/2,2.4,depth/2))
        .applyMatrix4(camera.matrixWorldInverse).getSize(new T.Vector3())
      camera.zoom=Math.min(size.width*.935/extents.x,size.height*.93/extents.y)
    }
    controls.update()
    camera.updateProjectionMatrix()
    invalidate()
  },[action,camera,size,invalidate])
  return <OrbitControls ref={ref} minZoom={1} maxZoom={180} maxPolarAngle={Math.PI*.46} enableDamping={false}/>
}

function Board({prompt,generated,group,hover,pick,selected,active,run}:BoardProps) {
  const ref=useRef<T.InstancedMesh>(null)
  const {gl,invalidate}=useThree()
  const last=useRef(0)
  const uniforms=useMemo(()=>({flash:{value:0}}),[])
  const fill=useMemo(()=>new T.InstancedBufferAttribute(new Float32Array(columns*rows*4),4).setUsage(T.DynamicDrawUsage),[])
  const count=prompt+generated
  useLayoutEffect(()=>{
    if(!active||!count||window.matchMedia('(prefers-reduced-motion: reduce)').matches)last.current=0
    else last.current=now()
  },[active,count,run])
  useLayoutEffect(()=>{
    const m=ref.current!
    const matrix=new T.Matrix4()
    for(let i=0;i<columns*rows;i++){
      const col=i%columns, row=Math.floor(i/columns)
      const n=T.MathUtils.clamp(count/group-col,0,1)
      const pinned=i===selected
      const h=.32+n*1.18+(pinned?.68:0)
      m.setMatrixAt(i,matrix.makeScale(1,h,1).setPosition(x(col),h/2,z(row)))
      fill.setXYZW(i,T.MathUtils.clamp(prompt/group-col,0,1),n,+pinned,+(col===Math.ceil(count/group)-1))
    }
    fill.needsUpdate=m.instanceMatrix.needsUpdate=true
    gl.domElement.dataset.prompt=String(prompt)
    gl.domElement.dataset.generated=String(generated)
    invalidate()
  },[fill,gl,prompt,generated,count,group,selected,invalidate])
  useFrame(()=>{
    const pulse=last.current?Math.max(0,1-(now()-last.current)*3.9):0
    uniforms.flash.value=pulse
    if(pulse)invalidate()
  })
  return <>
    <mesh position={[0,-1.18,0]}>
      <boxGeometry args={[width+1.2,.46,depth+1.22]}/>
      <meshBasicMaterial color="#070c14"/>
    </mesh>
    {Array.from({length:6},(_,bank)=><group key={bank} position={[0,0,z(bank*5+2)]}>
      <mesh position={[0,-.52,0]}>
        <boxGeometry args={[width+.75,1,5.56]}/>
        <meshBasicMaterial color="#101b27"/>
      </mesh>
      <mesh position={[0,-.1,0]}>
        <boxGeometry args={[width+.78,.08,5.6]}/>
        <meshBasicMaterial color="#455d75"/>
      </mesh>
      <mesh position={[0,-.52,2.79]}>
        <boxGeometry args={[1.8,.09,.03]}/>
        <meshBasicMaterial color={count?cyan:'#465669'}/>
      </mesh>
    </group>)}
    <instancedMesh ref={ref} args={[undefined,undefined,columns*rows]} frustumCulled={false}
      onPointerOut={()=>hover()}
      onPointerMove={e=>{e.stopPropagation();if(!e.buttons)hover(e.instanceId)}}
      onClick={e=>{e.stopPropagation();if(e.delta<5&&e.instanceId!==undefined)pick(e.instanceId)}}>
      <boxGeometry args={[1.17,1,.9]}>
        <primitive object={fill} attach="attributes-fill"/>
      </boxGeometry>
      <shaderMaterial vertexShader={vertex} fragmentShader={fragment} uniforms={uniforms}/>
    </instancedMesh>
  </>
}

class Guard extends Component<{fallback:()=>void;children:ReactNode}> {
  componentDidCatch(){this.props.fallback()}
  render(){return this.props.children}
}

function canRender(){
  if(new URLSearchParams(location.search).has('2d'))return false
  try{
    const gl=document.createElement('canvas').getContext('webgl2')
    gl?.getExtension('WEBGL_lose_context')?.loseContext()
    return !!gl
  }catch{return false}
}

// A flat view keeps the same layer/position mapping and inspection controls.
function Flat({prompt,generated,group,pick,hover,selected}:BoardProps){
  const ref=useRef<HTMLCanvasElement>(null)
  useLayoutEffect(()=>{
    const ctx=ref.current!.getContext('2d')!
    for(let i=0;i<rows*columns;i++){
      const row=Math.floor(i/columns), col=i%columns
      const x=col*32, y=(rows-row-1)*22
      ctx.fillStyle='#0e141c'
      ctx.fillRect(x,y,32,22)
      for(let j=0;j<group;j++){
        const t=col*group+j
        ctx.fillStyle=t<prompt?cyan:t<prompt+generated?violet:'#344657'
        ctx.fillRect(x+j*30/group,y,30/group,20)
      }
      if(i===selected){
        ctx.strokeStyle='white'
        ctx.lineWidth=3
        ctx.strokeRect(x+1.5,y+1.5,27,17)
      }
    }
  },[selected,prompt,generated,group])
  function index(e:React.PointerEvent|React.MouseEvent){
    const box=ref.current!.getBoundingClientRect()
    const layer=rows-1-Math.floor((e.clientY-box.top)/box.height*rows)
    const col=Math.floor((e.clientX-box.left)/box.width*columns)
    return T.MathUtils.clamp(layer,0,rows-1)*columns+T.MathUtils.clamp(col,0,columns-1)
  }
  return <canvas className="pg-flat" aria-label="2D KV cache" ref={ref}
    width={columns*32} height={rows*22} data-prompt={prompt} data-generated={generated}
    onPointerMove={e=>hover(index(e))} onPointerLeave={()=>hover()} onClick={e=>pick(index(e))}/>
}

export default function PlaygroundMap(props:Props){
  const {prompt,generated,limit,run}=props
  const [webgl,setWebgl]=useState(canRender)
  const [action,move]=useState<{view:View}>({view:'iso'})
  const [focused,setFocused]=useState<number>()
  const [pinned,setPinned]=useState<Point>()
  const count=prompt+generated
  const group=count<=128?4:count<=256?8:Math.max(16,Math.ceil(limit/columns))
  const selected=pinned?pinned.layer*columns+Math.floor(pinned.position/group):focused
  const layer=Math.floor((selected??0)/columns), col=(selected??0)%columns
  const start=col*group, end=Math.min(start+group,limit)
  const valid=T.MathUtils.clamp(count-start,0,group)
  const pin=(i:number)=>setPinned({layer:Math.floor(i/columns),position:i%columns*group})
  const pick=(i:number)=>pinned&&selected===i?setPinned(undefined):pin(i)
  const board={...props,group,selected,pick,hover:setFocused}
  useLayoutEffect(()=>{setPinned(undefined);setFocused(undefined)},[run])
  const fail=()=>setWebgl(false)
  const reset=()=>{move({view:'iso'});setPinned(undefined);setFocused(undefined)}
  return <section className="pg-map" aria-label="KV tensor map">
    <div className="pg-map-key">
      <span><i/>Prompt</span><span><i/>Answer</span><span><i/>Empty</span>
      <small>{!webgl?'2D · ':''}{rows} layers · {group} tokens/tile</small>
    </div>
    <div className="pg-map-stage" tabIndex={0} role="group" aria-label="Arrow keys inspect tiles. Escape clears selection."
      onKeyDown={e=>{
        const delta:Record<string,number>={ArrowRight:1,ArrowLeft:-1,ArrowUp:columns,ArrowDown:-columns}
        if(e.key==='Escape'){setPinned(undefined);setFocused(undefined)}
        else if(e.key in delta){
          e.preventDefault()
          pin(selected===undefined?0:T.MathUtils.clamp(selected+delta[e.key],0,rows*columns-1))
        }
      }}>
      {webgl?<Guard fallback={fail}>
        <Canvas orthographic camera={{position:[-52,64,84],near:.1,far:300}}
          gl={{alpha:true,antialias:true,preserveDrawingBuffer:true}} dpr={[1,1.7]} frameloop="demand"
          onCreated={({gl})=>{
            const el=gl.domElement
            el.setAttribute('aria-label','3D KV cache')
            el.addEventListener('webglcontextlost',()=>{if(el.isConnected)fail()},{once:true})
          }}>
          <Camera action={action}/>
          <mesh rotation={[-Math.PI/2,0,0]} position={[0,-1.6,0]}>
            <planeGeometry args={[180,180]}/>
            <shaderMaterial transparent depthWrite={false} vertexShader={groundVertex} fragmentShader={groundFragment} uniforms={{radius:{value:54}}}/>
          </mesh>
          <Board {...board}/>
        </Canvas>
      </Guard>:<Flat {...board}/>}
    </div>
    <div className="pg-map-bottom">
      {selected!==undefined?<div className="pg-map-info" role="status">
        <b>Layer {layer+1}</b>
        <span>Positions {start}–{end-1}</span>
        <code>{valid}/{group} cached</code>
        {pinned&&<button type="button" aria-label="Unpin tile" onClick={()=>setPinned(undefined)}><X/></button>}
      </div>:<small>{webgl?'Drag to orbit · ':''}Select a tile to inspect</small>}
      {webgl&&<div className="pg-map-nav">
        <button type="button" title="Isometric view" aria-label="Isometric view" onClick={()=>move({view:'iso'})}><Box/></button>
        <button type="button" title="Top view" aria-label="Top view" onClick={()=>move({view:'top'})}><Grid2X2/></button>
        <button type="button" title="Zoom out" aria-label="Zoom out" onClick={()=>move({view:'out'})}><Minus/></button>
        <button type="button" title="Zoom in" aria-label="Zoom in" onClick={()=>move({view:'in'})}><Plus/></button>
        <button type="button" title="Reset view" aria-label="Reset view" onClick={reset}><RotateCcw/></button>
      </div>}
    </div>
  </section>
}
