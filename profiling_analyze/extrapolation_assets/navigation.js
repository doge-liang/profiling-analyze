function initializeReportIndex(){
 const navigation=$('reportIndex');
 const links=[...navigation.querySelectorAll('a')];
 const sections=links.map(link=>document.querySelector(link.getAttribute('href')));
 const update=()=>{
  let active=0;
  const boundary=navigation.getBoundingClientRect().bottom+20;
  sections.forEach((section,index)=>{if(section.getBoundingClientRect().top<=boundary)active=index;});
  links.forEach((link,index)=>{if(index===active)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current');});
 };
 let queued=false;
 window.addEventListener('scroll',()=>{
  if(queued)return;
  queued=true;requestAnimationFrame(()=>{queued=false;update();});
 },{passive:true});
 window.addEventListener('hashchange',update);
 window.addEventListener('load',update);
 update();
}
