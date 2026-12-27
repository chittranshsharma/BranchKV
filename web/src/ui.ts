import { type Branch, type Frame, type Page } from './reducer'
export const num = (x:number) => x.toLocaleString('en-US')
export function bytes(n?:number|null) {
  if (n==null) return 'Unavailable'
  const power = n===0 ? 0 : Math.min(Math.floor(Math.log(n)/Math.log(1024)),3)
  return (n/1024**power).toLocaleString('en-US',{maximumFractionDigits:2})+' '+['B','KiB','MiB','GiB'][power]
}
export const pretty=(s:string)=>s.replaceAll('_',' ').replace(/^./, c=>c.toUpperCase())
export const duration=(ms?:number|null)=>ms==null?'Unavailable':(ms>=1000?(ms/1000).toFixed(2)+' s':ms.toFixed(1)+' ms')
export const palette=['#69a7ff','#b59afc','#65e5aa','#fc887b','#edc365','#ed90cc','#7ea7ff','#afdd77','#f3a379']
export const shared='#48dbef', amber='#ffc168'
export const color=(b?:Branch)=>palette[(b?.color ?? 0)%palette.length]
export function kind(p:Page) {
  return p.state==='out'||p.state==='in'?'Transfer':!p.valid?'Free':p.owners.length>1?'Shared':'Private'
}
export function shade(p:Page,frame:Frame) {
  return {Transfer:amber,Free:'#354556',Shared:shared,Private:color(frame.branches.get(p.owners[0]))}[kind(p)]
}
export const tokens=(p:Page)=>p.valid?num(p.start)+'–'+num(p.start+p.valid-1):'Empty'
export const tier=(key:string)=>key.startsWith('h')?'RAM':'Device'
export const lowerMotion=window.matchMedia('(prefers-reduced-motion: reduce)')
export function download(url:string,filename:string) {
  const a=document.createElement('a')
  a.href=url
  a.download=filename
  a.click()
}
