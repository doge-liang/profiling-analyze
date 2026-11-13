const $=id=>document.getElementById(id);
const colors=['#245bce','#16a18a','#ce9145','#8859bc','#8896aa','#d16679','#4c939f','#78634c','#a16dca','#5b8240','#b64a43','#436f98','#a78137','#508473','#916b81'];
const n=v=>v===null||v===undefined||!Number.isFinite(Number(v))?'—':Number(v).toLocaleString('zh-CN',{minimumFractionDigits:3,maximumFractionDigits:3});
const pct=v=>v===null||!Number.isFinite(v)?'—':(v>=0?'+':'')+v.toFixed(1)+'%';
const delta=v=>`<span class="${v>=0?'up':'down'}">${pct(v)}</span>`;
const charts=[];
function legend(id,labels){$(id).innerHTML=labels.map((s,i)=>`<span style="--c:${colors[i]}">${s}</span>`).join('');}
function axisNumber(value){
 const absolute=Math.abs(value);
 if(absolute>=1e6||(absolute>0&&absolute<.0001))return value.toExponential(1);
 return Number(value.toPrecision(3)).toLocaleString('zh-CN',{maximumSignificantDigits:3});
}
function chart(id,series,{bars=false,unit='ms',connect=true,xTitle='',yTitle='',yMaximum=null,precision=3}={}){
 const canvas=$(id),box=canvas.parentElement;
 yTitle=yTitle||'耗时（'+unit+'）';
 canvas.setAttribute('data-x-title',xTitle);canvas.setAttribute('data-y-title',yTitle);
 canvas.setAttribute('aria-label','横坐标 '+xTitle+'，纵坐标 '+yTitle);
 const old=charts.find(c=>c.id===id);if(old)charts.splice(charts.indexOf(old),1);
 const draw=()=>{
  const width=box.clientWidth,height=box.clientHeight,dpr=devicePixelRatio||1;
  if(width<=0||height<=0)return;
  canvas.width=width*dpr;canvas.height=height*dpr;
  const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);ctx.clearRect(0,0,width,height);
  const xs=[...new Set(series.flatMap(s=>s.points.map(p=>p.x)))].sort((a,b)=>typeof a==='number'?a-b:0);
  const observedMax=Math.max(0,...series.flatMap(s=>s.points.map(p=>p.y)).filter(v=>typeof v==='number'&&Number.isFinite(v)));
  const max=Number.isFinite(yMaximum)&&yMaximum>0?yMaximum:observedMax>0?Math.min(observedMax*1.15,Number.MAX_VALUE):1;
  const left=64,right=20,top=36,bottom=xTitle?52:36,w=width-left-right,h=height-top-bottom;
  const numeric=xs.every(v=>typeof v==='number');
  const x=i=>{
   if(bars)return left+w*(i+.5)/xs.length;
   if(xs.length===1)return left+w/2;
   return left+8+(numeric?(xs[i]-xs[0])/(xs[xs.length-1]-xs[0]):i/(xs.length-1))*(w-16);
  },y=v=>top+h-v/max*h;
  ctx.font='11px "Microsoft YaHei", sans-serif';ctx.fillStyle='#425672';ctx.textAlign='left';ctx.fillText('纵轴 · '+yTitle,7,16);
  for(let i=0;i<=4;i++){const value=max*(i/4),yy=y(value);ctx.strokeStyle='#e9edf3';ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(width-right,yy);ctx.stroke();ctx.strokeStyle='#94a3b8';ctx.beginPath();ctx.moveTo(left-4,yy);ctx.lineTo(left,yy);ctx.stroke();ctx.fillStyle='#617188';ctx.textAlign='right';ctx.fillText(axisNumber(value),left-8,yy+4);}
  ctx.strokeStyle='#94a3b8';ctx.beginPath();ctx.moveTo(left,top);ctx.lineTo(left,top+h);ctx.lineTo(width-right,top+h);ctx.stroke();
  const points=[];
  xs.forEach((v,i)=>{ctx.strokeStyle='#94a3b8';ctx.beginPath();ctx.moveTo(x(i),top+h);ctx.lineTo(x(i),top+h+4);ctx.stroke();ctx.textAlign='center';ctx.fillStyle='#617188';ctx.fillText(v,x(i),top+h+17);});
  if(xTitle){ctx.textAlign='center';ctx.fillStyle='#425672';ctx.fillText(xTitle,left+w/2,height-6);}
  series.forEach((s,j)=>{ctx.strokeStyle=s.color||colors[j%colors.length];ctx.fillStyle=s.color||colors[j%colors.length];ctx.lineWidth=2;
   const canConnect=connect&&s.connect!==false&&new Set(s.points.map(p=>p.x)).size===s.points.length;
   if(s.dashed)ctx.setLineDash([5,4]);else ctx.setLineDash([]);
   ctx.beginPath();let previousIndex=-2;
   [...s.points].sort((a,b)=>xs.indexOf(a.x)-xs.indexOf(b.x)).forEach(p=>{if(p.y===null||!Number.isFinite(p.y)){previousIndex=-2;return;}const index=xs.indexOf(p.x),xx=x(index),yy=y(p.y);if(previousIndex>=0)ctx.lineTo(xx,yy);else ctx.moveTo(xx,yy);previousIndex=index;});if(!bars&&canConnect)ctx.stroke();ctx.setLineDash([]);
   s.points.forEach(p=>{if(p.y===null||!Number.isFinite(p.y))return;const index=xs.indexOf(p.x),xx=x(index),yy=y(p.y);let hitX=xx;
    if(bars){const bw=Math.min(36,w/Math.max(xs.length,1)/series.length*.6);hitX=xx+(j-(series.length-1)/2)*(bw+3);ctx.fillRect(hitX-bw/2,yy,bw,top+h-yy);}else{ctx.beginPath();ctx.arc(xx,yy,4,0,Math.PI*2);ctx.fill();}
    points.push({x:hitX,y:yy,text:`${s.label}\n${p.x} · ${p.y.toLocaleString('zh-CN',{minimumFractionDigits:precision,maximumFractionDigits:precision})} ${unit}`});
   });
  });
  canvas.onpointermove=e=>{const rect=canvas.getBoundingClientRect(),xx=e.clientX-rect.left,yy=e.clientY-rect.top;const nearest=points.reduce((a,p)=>Math.hypot(p.x-xx,p.y-yy)<Math.hypot(a.x-xx,a.y-yy)?p:a,points[0]||{x:1e9,y:1e9});let tip=box.querySelector('.tooltip');if(!tip){tip=document.createElement('div');tip.className='tooltip';box.append(tip);}tip.hidden=Math.hypot(nearest.x-xx,nearest.y-yy)>45;tip.textContent=nearest.text||'';tip.style.left=Math.max(0,Math.min(width-230,xx+10))+'px';tip.style.top=Math.max(0,yy-60)+'px';};
  canvas.onpointerleave=()=>{const tip=box.querySelector('.tooltip');if(tip)tip.hidden=true;};
 };
 charts.push({id,draw});draw();
}
const dcNames={method1:'方法一 · 跨节点份额外推',method2:'方法二 · 历史通信比值外推',method3:'沿用实测',measured:'沿用实测'};
function methodDisplayText(value){
 const text=String(value);
 if(/^method[123]$/.test(text))return {method1:dcNames.method1,method2:dcNames.method2,method3:dcNames.measured}[text];
 if(/^[A-Za-z]:[\\/]/.test(text))return text;
 return text.replace(/方法一\s*[·（(]\s*跨节点份额外推[）)]?|方法一（逻辑通信倍率）|方法1估算|方法一|方法1/g,dcNames.method1).replace(/方法二\s*[·（(]\s*历史通信比值外推[）)]?|方法二（历史通信比值）|方法2估算|方法二|方法2/g,dcNames.method2);
}
function safe(value){return String(value??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('\"','&quot;').replaceAll("'",'&#39;');}
