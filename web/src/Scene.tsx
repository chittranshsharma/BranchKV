import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei/core/OrbitControls'
import { Line } from '@react-three/drei/core/Line'
import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState, type ComponentRef, type RefObject } from 'react'
import * as T from 'three'
import { slot } from './reducer'
import { cell, layout, matches, type Bank, type Layout, type SceneProps } from './layout'
import { amber, kind, lowerMotion, num, shade } from './ui'
import { groundFragment, groundVertex, tileFragment, tileVertex } from './material'

const measure=new URLSearchParams(location.search).has('measure')
const seconds=()=>performance.now()/1000
const NO_HIT=()=>{}

function Shelf({b,label}:{b:Bank;label:RefObject<HTMLSpanElement|null>}) {
  const w=b.width
  const d=b.depth
  const point=useMemo(()=>new T.Vector3(),[])
  // Project in the same frame as the camera. Keep the two DOM labels outside
  // Fiber so controls can move them without creating auxiliary React roots.
  useFrame(({camera,size})=>{
    const node=label.current
    if(!node) return
    point.set(b.x,2,b.z-d/2).project(camera)
    const x=Math.round((point.x+1)*size.width/2)
    const y=Math.round((1-point.y)*size.height/2)-5
    const placement='translate('+x+'px,'+y+'px) translate(-50%,-100%)'
    if(node.style.transform!==placement) node.style.transform=placement
  })
  return b.count>0 && <group position={[b.x,0,b.z]}>
    <mesh position={[0,-.47,0]} raycast={NO_HIT}>
      <boxGeometry args={[w,.68,d]}/>
      <meshBasicMaterial color="#0a1018"/>
    </mesh>
    <mesh position={[0,-.19,0]} raycast={NO_HIT}>
      <boxGeometry args={[w+.04,.082,d+.04]}/>
      <meshBasicMaterial color="#40566a"/>
    </mesh>
    <mesh position={[0,-.07,0]} raycast={NO_HIT}>
      <boxGeometry args={[w,.14,d]}/>
      <meshBasicMaterial color="#1a2531"/>
    </mesh>
  </group>
}

function Camera({map,cmd,pin,frame,focus}:SceneProps & {map:Layout}) {
  const ref=useRef<ComponentRef<typeof OrbitControls>>(null)
  const {camera,size,invalidate}=useThree()
  const previous=useRef<typeof cmd | null>(null)
  useLayoutEffect(()=>{
    const controls=ref.current
    if(!controls) return
    const resize=previous.current===cmd
    const op=resize && !['Top','Side','Fit'].includes(cmd.op)?'Reset':cmd.op
    previous.current=cmd
    const center=controls.target
    const delta=new T.Vector3()
    if (op==='In'||op==='Out') {
      camera.zoom=T.MathUtils.clamp(camera.zoom*(op==='In'?1.25:.8),1,210)
    } else if(op==='Rotate') {
      camera.position.sub(center).applyAxisAngle(camera.up,.2).add(center)
    } else if(['Left','Right','Up','Down'].includes(op)) {
      delta.set(op==='Left'?-1:op==='Right'?1:0,op==='Up'?1:op==='Down'?-1:0,0)
      delta.applyQuaternion(camera.quaternion).multiplyScalar(54/camera.zoom)
      center.add(delta)
      camera.position.add(delta)
    } else {
      const points:T.Vector3[]=[]
      const bounds=new T.Box3()
      if(op==='Fit') {
        const keys=pin?[pin]:focus?frame.branches.get(focus)?.pages:undefined
        for(const [k,v] of map.positions) if(keys?keys.includes(k):slot(k,frame).valid) bounds.expandByPoint(v)
        if(!bounds.isEmpty()) bounds.expandByScalar(2.5)
      }
      if(bounds.isEmpty()) bounds.copy(map.bounds)
      const {min,max}=bounds
      for(const x of [min.x,max.x]) for(const y of [min.y,max.y]) for(const z of [min.z,max.z]) points.push(new T.Vector3(x,y,z))
      const normal=new T.Vector3(-.67,.6,.88)
      if(op==='Top') normal.set(0,1,.001)
      if(op==='Side') normal.set(0,.12,1)
      if(op==='Fit') normal.copy(camera.position).sub(center)
      bounds.getCenter(center)
      camera.position.copy(center).addScaledVector(normal.normalize(),400)
      camera.lookAt(center)
      camera.updateMatrixWorld()
      const extent=new T.Box3().setFromPoints(points.map(p=>p.applyMatrix4(camera.matrixWorldInverse)))
      const wh=extent.getSize(new T.Vector3())
      camera.zoom=Math.min(132,size.width*.94/wh.x,size.height*.89/wh.y)
    }
    controls.update()
    camera.updateProjectionMatrix()
    invalidate()
  },[map,cmd,size,camera,invalidate])
  return <OrbitControls ref={ref} enableDamping={false} minZoom={.5} maxZoom={210} maxPolarAngle={Math.PI*.488}/>
}

function Tiles({map,frame,pin,focus,select,hint,filter,motion}:SceneProps & {map:Layout}) {
  const count=map.positions.size
  const keys=useMemo(()=>Array.from(map.positions.keys()),[map])
  const {invalidate}=useThree()
  const transitions=useRef(0)
  const prev=useRef<number | null>(null)
  const [hover,setHover]=useState<string>()
  const uniforms=useMemo(()=>({now:{value:0}}),[])
  const mesh=useMemo(()=>{
    const geo=new T.BoxGeometry(cell,1,cell)
    const material=new T.ShaderMaterial({vertexShader:tileVertex,fragmentShader:tileFragment,uniforms})
    const m=new T.InstancedMesh(geo,material,count)
    m.frustumCulled=false
    geo.setAttribute('info',new T.InstancedBufferAttribute(new Float32Array(count*4),4).setUsage(T.DynamicDrawUsage))
    geo.setAttribute('old',new T.InstancedBufferAttribute(new Float32Array(count*4),4).setUsage(T.DynamicDrawUsage))
    let i=0
    const matrix=new T.Matrix4()
    for(const v of map.positions.values()) {
      m.setMatrixAt(i,matrix.makeTranslation(v.x,0,v.z))
      m.setColorAt(i++,new T.Color())
    }
    m.instanceColor!.setUsage(T.DynamicDrawUsage)
    // The vertex shader scales each box independently. Test those exact bounds,
    // including a partially raised tile, and report only the frontmost face.
    const centers=Array.from(map.positions.values())
    const box=new T.Box3(), hit=new T.Vector3()
    const info=geo.attributes.info, old=geo.attributes.old
    m.raycast=({ray,near,far},results)=>{
      let index=-1, distance=far
      for(let i=0;i<count;++i){
        const {x,z}=centers[i]
        const t=T.MathUtils.smoothstep(uniforms.now.value-old.getW(i),0,.38)
        const height=T.MathUtils.lerp(old.getZ(i),info.getX(i),t)
        box.min.set(x-cell/2,0,z-cell/2)
        box.max.set(x+cell/2,height,z+cell/2)
        if(!ray.intersectBox(box,hit)) continue
        const d=hit.distanceTo(ray.origin)
        if(d>=near && d<distance){distance=d;index=i}
      }
      if(index>=0) results.push({distance,point:ray.at(distance,new T.Vector3()),instanceId:index,object:m})
    }
    return {m}
  },[map,count,uniforms])

  useEffect(()=>()=>{mesh.m.geometry.dispose();mesh.m.material.dispose();mesh.m.dispose()},[mesh])
  useLayoutEffect(()=>{
    const m=mesh.m
    const attrs=m.geometry.attributes
    const info=attrs.info as T.InstancedBufferAttribute
    const old=attrs.old as T.InstancedBufferAttribute
    const color=m.instanceColor!
    const swatch=new T.Color()
    const animate=prev.current!==null && frame.event.seq>prev.current && !lowerMotion.matches
    let updated=false
    const now=seconds()
    for(let i=0;i<count;i++) {
      const key=keys[i]
      const p=slot(key,frame)
      const dim=(focus&&!p.owners.includes(focus)) || !matches(p,filter)
      const active=p.valid || p.state==='out' || p.state==='in' ? 1 : 0
      const paired=kind(p)==='Shared'?1:0
      const marked=pin===key || hover===key || (motion && (key===motion.src || key===motion.dst))?1:0
      const height=(active?1.21:.41)+(key===pin?.62:key===hover?.3:0)
      swatch.set(shade(p,frame)).convertLinearToSRGB()
      if(dim && !marked) swatch.multiplyScalar(active?.51:.78)
      if(marked) swatch.lerp(new T.Color(1,1,1),.25)
      if(info.getX(i)===Math.fround(height) && info.getY(i)===active && info.getZ(i)===paired && info.getW(i)===marked &&
         color.getX(i)===Math.fround(swatch.r) && color.getY(i)===Math.fround(swatch.g) && color.getZ(i)===Math.fround(swatch.b)) continue
      const last=info.getX(i)
      const move=animate && last!==Math.fround(height)
      if(move) transitions.current=now+.4
      old.setXYZW(i,0,0,move?last:height,move?now:0)
      info.setXYZW(i,height,active,paired,marked)
      m.setColorAt(i,swatch)
      info.addUpdateRange(i*4,4)
      old.addUpdateRange(i*4,4)
      color.addUpdateRange(i*3,3)
      updated=true
    }
    if(updated) info.needsUpdate=old.needsUpdate=color.needsUpdate=true
    prev.current=frame.event.seq
    invalidate()
  },[mesh,frame,count,pin,filter,focus,hover,keys,motion,invalidate])

  useFrame(()=>{
    uniforms.now.value=seconds()
    if(uniforms.now.value<transitions.current) invalidate()
  })

  return <primitive object={mesh.m}
    onPointerOut={()=>{setHover(undefined);hint()}}
    onPointerDown={()=>hint()}
    onPointerMove={(e:{instanceId:number,clientX:number,clientY:number,buttons:number,stopPropagation:()=>void})=>{
      e.stopPropagation()
      if(e.buttons || e.instanceId==null) return
      const key=keys[e.instanceId]
      if(hover!==key) setHover(key)
      hint({key,x:e.clientX,y:e.clientY})
    }}
    onClick={(e:{instanceId:number,delta:number,stopPropagation:()=>void})=>{e.stopPropagation();if(e.delta<5 && e.instanceId!=null) {hint();select(keys[e.instanceId])}}}/>
}

function Connection({a,b}:{a:T.Vector3,b:T.Vector3}) {
  const {invalidate}=useThree()
  const bead=useRef<T.Mesh>(null)
  const {points,curve,start}=useMemo(()=>{
    const from=a.clone().setY(1.5)
    const to=b.clone().setY(1.5)
    const apex=from.clone().lerp(to,.5).setY(3.5+a.distanceTo(b)*.28)
    const curve=new T.QuadraticBezierCurve3(from,apex,to)
    return {points:curve.getPoints(36),curve,start:seconds()}
  },[a,b])
  useFrame(()=>{
    if(!bead.current) return
    const t=lowerMotion.matches?1:Math.min(1,(seconds()-start)*1.2)
    curve.getPoint(t,bead.current.position)
    if(t<1) invalidate()
  })
  return <>
    <Line points={points} color={amber} lineWidth={2} raycast={NO_HIT}/>
    <mesh ref={bead} raycast={NO_HIT}>
      <sphereGeometry args={[.25,12,9]}/><meshBasicMaterial color="#fff1c2"/>
    </mesh>
  </>
}

function FrameMonitor() {
  const {gl}=useThree()
  const samples=useRef<number[]>([])
  useFrame(()=>{
    const t=performance.now()
    const times=samples.current
    if(times.length>3600) times.splice(0,600)
    times.push(t)
    Object.assign(gl.domElement,{frameTimes:times})
  })
  return null
}

export default memo(function Scene(props:SceneProps) {
  const {frame,motion,fail}=props
  const deviceLabel=useRef<HTMLSpanElement>(null)
  const hostLabel=useRef<HTMLSpanElement>(null)
  const {capacity,host_capacity}=frame.config
  const map=useMemo(()=>layout(frame.config),[capacity,host_capacity])
  const a=motion?.src && map.positions.get(motion.src)
  const b=motion?.dst && map.positions.get(motion.dst)
  let g=0,h=0
  for(const p of frame.pages.values()) if(p.valid) { if(p.key[0]==='g') g++; else h++ }
  const radius=map.bounds.getSize(new T.Vector3()).length()*.76
  return <><Canvas orthographic camera={{near:.01,far:1200,position:[-250,200,300]}}
    dpr={[1,map.positions.size>3000?1.2:1.6]}
    frameloop={measure?'always':'demand'}
    gl={{antialias:true,alpha:true,preserveDrawingBuffer:true}}
    onCreated={({gl})=>{
      // Fiber releases the previous renderer after a view switch.
      const canvas=gl.domElement
      canvas.addEventListener('webglcontextlost',()=>{
        if(canvas.isConnected) fail()
      },{once:true})
      gl.domElement.dataset.slots=String(map.positions.size)
    }}>
    {measure && <FrameMonitor/>}
    <Camera {...props} map={map}/>
    <mesh rotation={[-Math.PI/2,0,0]} position={[0,-1,0]} raycast={NO_HIT}>
      <planeGeometry args={[radius*4,radius*4]}/>
      <shaderMaterial transparent depthWrite={false} vertexShader={groundVertex} fragmentShader={groundFragment} uniforms={{radius:{value:radius}}}/>
    </mesh>
    <Shelf b={map.device} label={deviceLabel}/>
    <Shelf b={map.host} label={hostLabel}/>
    <Tiles {...props} map={map}/>
    {a && b && <Connection key={motion?.seq} a={a} b={b}/>}
  </Canvas>
  <span className="tier-label" ref={deviceLabel}>{map.device.label}<b>{num(g)} / {num(capacity)}</b></span>
  {host_capacity>0&&<span className="tier-label" ref={hostLabel}>{map.host.label}<b>{num(h)} / {num(host_capacity)}</b></span>}
  </>
})
