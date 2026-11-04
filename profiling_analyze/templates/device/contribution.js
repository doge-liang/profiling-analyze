const CONTRIBUTION_DIMENSIONS=[
 {key:'cube',label:'Cube',indices:[0],color:'#2366c8'},
 {key:'vector',label:'Vector',indices:[1],color:'#009d84'},
 {key:'mte2',label:'AIC MTE2',indices:[2],color:'#8b5be2'},
 {key:'aiv_mte2',label:'AIV MTE2',indices:[3],color:'#d5779f'}
];
function contributionValue(op,key){
 const dimension=CONTRIBUTION_DIMENSIONS.find(d=>d.key===key);
 if(!dimension)throw new RangeError('Unknown resource dimension: '+key);
 const available=dimension.indices.map(i=>op.components?.[i]).filter(v=>v&&v[1]>0&&Number.isFinite(v[0])&&v[0]>=0);
 return available.length?available.reduce((n,v)=>n+v[0],0):null;
}
function sortContributionOperators(ops,key){
 return [...ops].sort((a,b)=>{
  const x=contributionValue(a,key),y=contributionValue(b,key);
  if(x==null&&y!=null)return 1;
  if(y==null&&x!=null)return -1;
  return (x==null?0:y-x)||b.total-a.total||a.id-b.id;
 });
}
function contributionTotals(ops){
 return Object.fromEntries(CONTRIBUTION_DIMENSIONS.map(d=>[d.key,ops.reduce((n,o)=>n+(contributionValue(o,d.key)??0),0)]));
}
