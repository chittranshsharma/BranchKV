import * as THREE from 'three'
import { type Config, type Frame, type Page, type Event } from './reducer'
import { kind } from './ui'

const aisle=.78
const bankWidth=8
const pitch=bankWidth+aisle
export const cell=.905
export type Bank={
  count:number
  columns:number
  rows:number
  x:number
  z:number
  width:number
  depth:number
  label:string
}
export type Layout={
  bounds:THREE.Box3
  device:Bank
  host:Bank
  positions:Map<string,THREE.Vector3>
}

// Only pool geometry determines coordinates. The same slot never changes its x,z.
function bank(count:number, label:string, aspect:number):Bank {
  if(count>0 && count<64){
    const columns=Math.ceil(Math.sqrt(count)),rows=Math.ceil(count/columns)
    return {count,columns,rows,x:0,z:0,width:columns+1,depth:rows+1,label}
  }
  const groups=Math.ceil(count/64)
  const columns=Math.max(1, Math.round(Math.sqrt(groups*aspect)))
  const rows=Math.ceil(groups/columns)
  return {count,columns,rows,x:0,z:0,width:columns*pitch-aisle+1,depth:rows*pitch-aisle+1,label}
}
export function layout(c:Config):Layout {
  const device=bank(c.capacity,'Device',1)
  const host=bank(c.host_capacity,'RAM',.5)
  host.x=(device.width+host.width)/2+3.4
  host.z=(device.depth-host.depth)/2
  const positions=new Map<string,THREE.Vector3>()
  const bounds=new THREE.Box3()
  for(const b of [device,host]) {
    if(!b.count) continue
    bounds.expandByPoint(new THREE.Vector3(b.x-b.width/2,-.9,b.z-b.depth/2))
    bounds.expandByPoint(new THREE.Vector3(b.x+b.width/2,2,b.z+b.depth/2))
    for(let i=0; i<b.count; i++) {
      const block=Math.floor(i/64)
      const stride=b.count<64?b.columns:8
      const x=b.x-b.width/2+1+Math.floor(block/b.rows)*pitch+i%stride
      const z=b.z+b.depth/2-1-block%b.rows*pitch-Math.floor(i%64/stride)
      positions.set((b===device?'g':'h')+i,new THREE.Vector3(x,0,z))
    }
  }
  return {device,host,bounds,positions}
}
export type CameraOp = 'Isometric'|'Top'|'Side'|'Fit'|'Reset'|'In'|'Out'|'Rotate'|'Left'|'Right'|'Up'|'Down'
export type CameraCommand={op:CameraOp}
export type SceneProps={
  frame:Frame
  motion?:Event
  pin?:string
  select:(key?:string)=>void
  filter:string
  focus?:string
  cmd:CameraCommand
  hint:(h?:{key:string,x:number,y:number})=>void
  fail:()=>void
}
export function matches(p:Page,f:string) {
  return f==='All' || (f==='RAM'?p.key[0]==='h':f==='Device'?p.key[0]==='g':kind(p)===f)
}
