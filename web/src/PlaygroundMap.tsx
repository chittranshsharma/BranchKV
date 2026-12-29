import { Component, useLayoutEffect, useMemo, useRef, useState, type ComponentRef, type ReactNode } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei/core/OrbitControls'
import { Box, Grid2X2, Minus, Plus, RotateCcw, X } from 'lucide-react'
import * as T from 'three'
import { groundFragment, groundVertex } from './material'
import './playground-map.css'

type Fork={shared:number; a:number; b:number}
type Props={prompt:number; generated:number; limit:number; run:number; active:boolean; fork?:Fork}
type View='iso'|'top'|'in'|'out'
type Point={lane:number; layer:number; position:number}
type BoardProps=Props & {
  lane?:number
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
const tiles=columns*rows
const bridge=28, split=depth/2+4, center=(width+bridge)/2
const lanes=[
  {key:'shared',label:'Shared',color:cyan,x:-center,z:0},
  {key:'a',label:'A',color:violet,x:center,z:-split},
  {key:'b',label:'B',color:'#ffb65c',x:center,z:split},
] as const
const forkWidth=width*2+bridge+2, forkDepth=depth+split*2+2
// These traces show both continuations reading the same prefix.
const traces=lanes.slice(1).flatMap(({z,color})=>[-2,0,2].map(offset=>{
  const from=z*.15+offset, to=z+offset
  return {color,from,to,path:new T.CubicBezierCurve3(
    new T.Vector3(-bridge/2,0,from),new T.Vector3(1,0,from),
    new T.Vector3(-1,0,to),new T.Vector3(bridge/2,0,to))}
}))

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
uniform vec3 tint;
void main(){
  float x=clamp(stripe,.001,.999);
  float ink=1.-step(state.y,x);
  vec3 shade=mix(tint,vec3(.714,.588,1.),step(state.x,x));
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

function Camera({action,fork}:{action:{view:View};fork:boolean}) {
  const {camera,size,invalidate}=useThree()
  const ref=useRef<ComponentRef<typeof OrbitControls>>(null)
  const prev=useRef<typeof action|null>(null)
  useLayoutEffect(()=>{
    const controls=ref.current
    if(!controls)return
    const op=action.view
    const resize=action===prev.current
    const initialized=prev.current!==null
    prev.current=action
    if(initialized&&!resize && (op==='in'||op==='out')){
      camera.zoom=T.MathUtils.clamp(camera.zoom*(op==='in'?1.25:.8),1,180)
    }else{
      if(!resize) {
        controls.target.set(0,0,0)
        if(op==='top')camera.position.set(0,100,.001)
        else if(fork)camera.position.set(-24,90,100)
        else camera.position.set(-52,64,84)
      }
      camera.lookAt(controls.target)
      camera.updateMatrixWorld()
      const board=new T.Box3(new T.Vector3(-width/2,-1.4,-depth/2),new T.Vector3(width/2,2.4,depth/2))
      const bounds=new T.Box3()
      if(fork){
        // Fit the three projected boards, excluding the two empty corners by the trunk.
        for(const {x,z} of lanes){
          bounds.union(board.clone().translate(new T.Vector3(x,0,z)).applyMatrix4(camera.matrixWorldInverse))
        }
        const shift=bounds.getCenter(new T.Vector3()).setZ(0).applyQuaternion(camera.quaternion)
        controls.target.add(shift)
        camera.position.add(shift)
      }else bounds.copy(board).applyMatrix4(camera.matrixWorldInverse)
      const extents=bounds.getSize(new T.Vector3())
      camera.zoom=Math.min(size.width*.935/extents.x,size.height*.93/extents.y)
    }
    controls.update()
    camera.updateProjectionMatrix()
    invalidate()
  },[action,camera,size,invalidate,fork])
  return <OrbitControls ref={ref} minZoom={1} maxZoom={180} maxPolarAngle={Math.PI*.46} enableDamping={false}/>
}

function Board({prompt,generated,group,hover,pick,selected,active,run,lane=0,fork}:BoardProps) {
  const ref=useRef<T.InstancedMesh>(null)
  const {invalidate}=useThree()
  const last=useRef(0)
  const color=lanes[lane].color
  const uniforms=useMemo(()=>({flash:{value:0},tint:{value:new T.Color(color).convertLinearToSRGB()}}),[color])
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
      const pinned=i+lane*tiles===selected
      const h=.32+n*1.18+(pinned?.68:0)
      m.setMatrixAt(i,matrix.makeScale(1,h,1).setPosition(x(col),h/2,z(row)))
      fill.setXYZW(i,T.MathUtils.clamp(prompt/group-col,0,1),n,+pinned,+(col===Math.ceil(count/group)-1))
    }
    fill.needsUpdate=m.instanceMatrix.needsUpdate=true
    invalidate()
  },[fill,prompt,count,group,selected,invalidate,lane])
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
    {fork&&<mesh position={[lane?-width/2-.66:width/2+.66,-.2,0]}>
      <boxGeometry args={[.52,.8,depth+1]}/>
      <meshBasicMaterial color={color}/>
    </mesh>}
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
        <meshBasicMaterial color={count?color:'#465669'}/>
      </mesh>
    </group>)}
    <instancedMesh ref={ref} args={[undefined,undefined,columns*rows]} frustumCulled={false}
      onPointerOut={()=>hover()}
      onPointerMove={e=>{e.stopPropagation();if(!e.buttons&&e.instanceId!==undefined)hover(lane*tiles+e.instanceId)}}
      onClick={e=>{e.stopPropagation();if(e.delta<5&&e.instanceId!==undefined)pick(lane*tiles+e.instanceId)}}>
      <boxGeometry args={[1.17,1,.9]}>
        <primitive object={fill} attach="attributes-fill"/>
      </boxGeometry>
      <shaderMaterial vertexShader={vertex} fragmentShader={fragment} uniforms={uniforms}/>
    </instancedMesh>
  </>
}

function Cache({board}:{board:BoardProps}){
  const {gl}=useThree()
  const {fork,prompt,generated}=board
  useLayoutEffect(()=>{
    const data=gl.domElement.dataset
    if(fork){
      for(const {key} of lanes)data[key]=String(fork[key])
    }else{
      data.prompt=String(prompt)
      data.generated=String(generated)
    }
  },[fork,prompt,generated,gl])
  if(!fork)return <Board {...board}/>
  return <>
    {traces.map(({color,path},i)=><mesh key={i}>
      <tubeGeometry args={[path,32,.28,8,false]}/>
      <meshBasicMaterial color={color}/>
    </mesh>)}
    {lanes.map(({key,x,z},lane)=><group key={key} position={[x,0,z]}>
      <Board {...board} lane={lane} prompt={fork[key]} generated={0}/>
    </group>)}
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

function FlatFork({fork,group,selected,hover,pick}:BoardProps & {fork:Fork}){
  const ref=useRef<HTMLCanvasElement>(null)
  useLayoutEffect(()=>{
    const el=ref.current!, ctx=el.getContext('2d')!
    ctx.setTransform(el.width/forkWidth,0,0,el.height/forkDepth,el.width/2,el.height/2)
    ctx.clearRect(-forkWidth/2,-forkDepth/2,forkWidth,forkDepth)
    for(const {color,from,to} of traces){
      ctx.strokeStyle=color
      ctx.lineWidth=.5
      ctx.beginPath()
      ctx.moveTo(-bridge/2,from)
      ctx.bezierCurveTo(1,from,-1,to,bridge/2,to)
      ctx.stroke()
    }
    lanes.forEach((lane,n)=>{
      ctx.fillStyle=lane.color
      ctx.fillRect(n?bridge/2-.8:-bridge/2,lane.z-depth/2,.8,depth)
      for(let i=0;i<tiles;i++){
        const col=i%columns, row=Math.floor(i/columns)
        const left=lane.x+x(col)-.58, top=lane.z+z(row)-.45
        const fill=T.MathUtils.clamp(fork[lane.key]/group-col,0,1)
        ctx.fillStyle='#344657'
        ctx.fillRect(left,top,1.16,.9)
        ctx.fillStyle=lane.color
        ctx.fillRect(left,top,1.16*fill,.9)
        if(selected===n*tiles+i){
          ctx.strokeStyle='white'
          ctx.lineWidth=.32
          ctx.strokeRect(left,top,1.16,.9)
        }
      }
    })
  },[fork,group,selected])
  function index(e:React.PointerEvent|React.MouseEvent){
    const rect=ref.current!.getBoundingClientRect()
    const px=((e.clientX-rect.left)/rect.width-.5)*forkWidth
    const pz=((e.clientY-rect.top)/rect.height-.5)*forkDepth
    const n=lanes.findIndex(l=>Math.abs(px-l.x)<=width/2&&Math.abs(pz-l.z)<=depth/2)
    if(n<0)return
    let col=0,row=0
    while(col<columns-1&&px-lanes[n].x>(x(col)+x(col+1))/2)col++
    while(row<rows-1&&pz-lanes[n].z<(z(row)+z(row+1))/2)row++
    return n*tiles+row*columns+col
  }
  return <canvas ref={ref} className="pg-flat" aria-label="2D KV cache"
    width={Math.round(forkWidth*12)} height={Math.round(forkDepth*12)}
    data-shared={fork.shared} data-a={fork.a} data-b={fork.b}
    onPointerMove={e=>hover(index(e))} onPointerLeave={()=>hover()}
    onClick={e=>{const i=index(e);if(i!==undefined)pick(i)}}/>
}

export default function PlaygroundMap(props:Props){
  const {prompt,generated,limit,run,fork}=props
  const [webgl,setWebgl]=useState(canRender)
  const [action,move]=useState<{view:View}>({view:'iso'})
  const [focused,setFocused]=useState<number>()
  const [pinned,setPinned]=useState<Point>()
  const count=prompt+generated
  const group=fork?Math.max(2,Math.ceil(Math.max(fork.shared,fork.a,fork.b)/columns)):
    count<=128?4:count<=256?8:Math.max(16,Math.ceil(limit/columns))
  // Keep a pin on its original lane and token when a growing run changes the scale.
  const selected=pinned?pinned.lane*tiles+pinned.layer*columns+
    Math.min(columns-1,Math.floor(pinned.position/group)):focused
  const laneIndex=Math.floor((selected??0)/tiles), lane=lanes[laneIndex]
  const layer=Math.floor((selected??0)%tiles/columns), col=(selected??0)%columns
  const offset=fork&&lane.key!=='shared'?fork.shared:0
  const valid=T.MathUtils.clamp((fork?fork[lane.key]:count)-col*group,0,group)
  const start=offset+col*group, end=fork?start+valid:Math.min(start+group,limit)
  const pin=(i:number)=>setPinned({lane:Math.floor(i/tiles),layer:Math.floor(i%tiles/columns),position:i%columns*group})
  const pick=(i:number)=>pinned&&selected===i?setPinned(undefined):pin(i)
  const board={...props,group,selected,pick,hover:setFocused}
  const branching=!!fork
  useLayoutEffect(()=>{setPinned(undefined);setFocused(undefined)},[run,branching])
  const fail=()=>setWebgl(false)
  const reset=()=>{move({view:'iso'});setPinned(undefined);setFocused(undefined)}
  return <section className={fork?'pg-map pg-fork-map':'pg-map'} aria-label="KV tensor map">
    {fork?<div className="pg-map-key">
      {lanes.map(({key,label,color})=><span key={key}>
        <i style={{background:color}}/>{label} <b style={{color}}>{fork[key]}</b>
      </span>)}
      <small>{!webgl?'2D · ':''}Logical positions · {rows} layers · {group} tokens/tile</small>
    </div>:<div className="pg-map-key">
      <span><i/>Prompt</span><span><i/>Answer</span><span><i/>Empty</span>
      <small>{!webgl?'2D · ':''}{rows} layers · {group} tokens/tile</small>
    </div>}
    <div className="pg-map-stage" tabIndex={0} role="group"
      aria-label={(fork?'S, A and B select the shared prefix or a branch. ':'')+'Arrow keys inspect tiles. Escape clears selection.'}
      onKeyDown={e=>{
        const delta:Record<string,number>={ArrowRight:1,ArrowLeft:-1,ArrowUp:columns,ArrowDown:-columns}
        if(e.key==='Escape'){setPinned(undefined);setFocused(undefined)}
        else if(fork&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&/^[sab]$/i.test(e.key)){
          pin('sab'.indexOf(e.key.toLowerCase())*tiles+layer*columns+col)
        }
        else if(e.key in delta){
          e.preventDefault()
          if(selected===undefined)pin(0)
          else if(fork){
            const base=laneIndex*tiles
            const low=Math.abs(delta[e.key])===1?base+layer*columns:base+col
            const high=Math.abs(delta[e.key])===1?low+columns-1:low+(rows-1)*columns
            pin(T.MathUtils.clamp(selected+delta[e.key],low,high))
          }else pin(T.MathUtils.clamp(selected+delta[e.key],0,tiles-1))
        }
      }}>
      {webgl?<Guard fallback={fail}>
        <Canvas key={String(branching)} orthographic camera={{position:[-52,64,84],near:.1,far:300}}
          gl={{alpha:true,antialias:true,preserveDrawingBuffer:true}} dpr={[1,1.7]} frameloop="demand"
          onCreated={({gl})=>{
            const el=gl.domElement
            el.setAttribute('aria-label','3D KV cache')
            el.addEventListener('webglcontextlost',()=>{if(el.isConnected)fail()},{once:true})
          }}>
          <Camera action={action} fork={branching}/>
          <mesh rotation={[-Math.PI/2,0,0]} position={[0,-1.6,0]}>
            <planeGeometry args={[180,180]}/>
            <shaderMaterial transparent depthWrite={false} vertexShader={groundVertex} fragmentShader={groundFragment} uniforms={{radius:{value:54}}}/>
          </mesh>
          <Cache board={board}/>
        </Canvas>
      </Guard>:fork?<FlatFork {...board} fork={fork}/>:<Flat {...board}/>}
    </div>
    <div className="pg-map-bottom">
      {selected!==undefined?<div className="pg-map-info" role="status">
        {fork&&<b style={{color:lane.color}}>{lane.label}</b>}
        <b>Layer {layer+1}</b>
        {fork&&!valid?<span>Empty tile</span>:fork&&valid===1?<span>Position {start}</span>:<span>Positions {start}–{end-1}</span>}
        <code style={fork?{color:lane.color}:undefined}>{valid}/{group} cached</code>
        {pinned&&<button type="button" aria-label="Unpin tile" onClick={()=>setPinned(undefined)}><X/></button>}
      </div>:<small>{webgl?'Drag to orbit · ':''}{fork?<>Inspect a tile<span> · S / A / B to switch</span></>:'Select a tile to inspect'}</small>}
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
