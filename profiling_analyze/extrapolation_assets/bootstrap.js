initializeCalculator();
initializeReport();
initializeReportIndex();
let resizeTimer;
window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{charts.forEach(c=>c.draw());renderOperatorDiagnostics();},120);});
