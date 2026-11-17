const EQUATIONS = [
 {group:'节点与 EP',title:'EP 组节点数换算',tex:String.raw`EP_t=\begin{cases}EP_{\mathrm{cfg}} & N_t=\lceil EP_{\mathrm{cfg}}/R_{\mathrm{node}}\rceil\\N_tR_{\mathrm{node}} & \text{otherwise}\end{cases}`,note:'Rnode 为每节点参与 Rank 数，EPcfg 为归档目标 EP。节点数保持归档值时沿用配置 EP，调整节点数后按每节点参与 Rank 数换算。'},
 {group:'GroupMatMul 与 TopK',title:'TopK 缩放',tex:String.raw`r_K^{(r)}=\frac{K_t^{(r)}}{K_s^{(r)}},\qquad G_t^{(r,a)}=\begin{cases}G_s^{(r,a)}r_K^{(r)} & \text{TopK scaling}\\G_s^{(r,a)} & \text{measured baseline}\end{cases}`,note:'主模型与草稿分别使用各自 TopK。源 TopK 取当前 case 的显式源配置，G 表示路由阶段 GroupMatMul 内核子集的单层累计耗时。'},
 {group:'Dispatch / Combine',title:'方法一 · 远端份额比',tex:String.raw`r_N=\frac{1-\ell/EP_t}{1-\ell/EP_s}`,note:'interhost 范围的 ℓ 为节点内参与 Rank 数，all_remote / remote 范围取 1。intranode 仅支持 EP 保持源配置，份额倍率为 1。EP、DP、物理卡与每卡参与芯片数分别来自配置。'},
 {group:'Dispatch / Combine',title:'方法一 · 通信耗时',tex:String.raw`\begin{aligned}D_t^{(r,a)}&=D_s^{(r,a)}r_K^{(r)}r_N+\varepsilon\\C_t^{(r,a)}&=C_s^{(r,a)}r_K^{(r)}r_N+\varepsilon\end{aligned}`,note:'默认每次 Dispatch、Combine 各附加 ε=0.014 ms。源耗时整体参与倍率换算。'},
 {group:'Dispatch / Combine',title:'方法二 · 分方向历史耗时比',tex:String.raw`\begin{aligned}D_t^{(r,a)}&=D_s^{(r,a)}r_K^{(r)}\frac{h_D(EP_t,B)}{h_D(16,B)}\\C_t^{(r,a)}&=C_s^{(r,a)}r_K^{(r)}\frac{h_C(EP_t,B)}{h_C(16,B)}\end{aligned}`,note:'send 与 return 分别确定 Dispatch、Combine 的倍率，并按每 DP Batch Size 选择参考记录。方法二的附加调用开销为 0。'},
 {group:'Dispatch / Combine',title:'历史参考的 log₂ 拟合',tex:String.raw`\begin{aligned}\bar y&=\frac{y_{32}+y_{64}+y_{128}}{3},\quad b=\frac{y_{128}-y_{32}}{2}\\\widehat y(EP)&=\bar y+b\bigl(\log_2 EP-6\bigr)\end{aligned}`,note:'EP32/64/128 为历史参考点，EP16 使用上式外推。本方法的参考转移范围为 EP16→EP128。参考单位标为 unknown，以共同单位相消的比值参与计算。'},
 {group:'Dispatch / Combine',title:'沿用实测',tex:String.raw`D_t^{(r,a)}=D_s^{(r,a)},\qquad C_t^{(r,a)}=C_s^{(r,a)}`,note:'保留单层 Dispatch / Combine 的实测参考耗时，再按目标各类层数汇总。GroupMatMul 的方法由独立选项控制。'},
 {group:'从减层到全层',title:'层内增量',tex:String.raw`\begin{aligned}\Delta W^{(r,a)}&=(G_t-G_s)+(D_t-D_s)+(C_t-C_s)\\W_t^{(r,a)}&=W_s^{(r,a)}+\Delta W^{(r,a)}\end{aligned}`,note:'源层区间已含算子成本，目标层只追加增量。HCA、CSA、草稿 SWA 分别取参考均值。'},
 {group:'从减层到全层',title:'全层周期',tex:String.raw`\begin{aligned}R_t={}&n_H\overline W_{t,H}+n_C\overline W_{t,C}+n_D\overline W_{t,D}\\&+g_{s,M}+(L_t-8)\overline g_M+g_{s,D}+U_s\end{aligned}`,note:'nH、nC、nD 取目标模型配置中的类别计数。新增主层按常规层间衔接均值补充衔接成本。草稿层数保持为 3。'},
 {group:'从减层到全层',title:'轮次剩余区间',tex:String.raw`U_s=R_s-T_{s,M}-T_{s,D}`,note:'Ts,M、Ts,D 为完整源主/草稿层链，均含内部衔接。主草稿切换与轮次尾部保留一次。主第 0 层排除于参考均值之外。'},
 {group:'平均每层算子变化',title:'平均每层增量与增幅',tex:String.raw`\Delta\bar t_{op}^{(r,a)}=\bar t_{t,op}^{(r,a)}-\bar t_{s,op}^{(r,a)},\qquad \delta_{op}^{(r,a)}=\left(\frac{\bar t_{t,op}^{(r,a)}}{\bar t_{s,op}^{(r,a)}}-1\right)\times100\%`,note:'op 为 GMM、Dispatch 或 Combine，r 为主/草稿角色，a 为层类别。增加值与百分比使用同一角色、同一层类别的平均每层实测参考。'},
 {group:'周期、TPOT 与吞吐',title:'TPOT 与单卡吞吐',tex:String.raw`\begin{aligned}\mathrm{TPOT}&=\frac{R_t}{N_{\mathrm{eff}}}\\Q_{\mathrm{card}}&=\frac{B\,DP_t\,N_{\mathrm{eff}}\,1000}{R_t\,N_{\mathrm{dev},t}}\end{aligned}`,note:'R 以 ms 计。Neff 含 bonus，来自对应 case 的配置。DP 与物理卡数分别使用显式输入。'}
];
function equationNode(tex, inline=false) {
 const node=document.createElement(inline?'span':'div');
 node.className=inline?'math-inline':'math-block';
 katex.render(tex,node,{displayMode:!inline,throwOnError:true,trust:false,strict:'error'});
 return node;
}
function sourceMathTex(text) {
 if(typeof text!=='string'||!text.startsWith('R=NHCA*mean'))return null;
 const epsilon=text.includes('0.014ms')?'0.014':'0';
 return String.raw`\begin{aligned}R_t={}&n_H\overline{(W_H+\Delta_H)}+n_C\overline{(W_C+\Delta_C)}+n_D\overline{(W_D+\Delta_D)}\\&+g_{s,M}+(L_t-L_s)\overline g_M+g_{s,D}+U_s\\\Delta={}&D_s(m_D-1)+C_s(m_C-1)+G_s(r_K-1)+2\varepsilon\\\varepsilon={}&`+epsilon+String.raw`\,\mathrm{ms}\end{aligned}`;
}
function renderReportEquations() {
 const parent=document.getElementById('equationCards');
 let previous='';
 for(const equation of EQUATIONS){
  if(equation.group!==previous){const heading=document.createElement('h3');heading.textContent=equation.group;heading.className='equation-group';parent.append(heading);previous=equation.group;}
  const article=document.createElement('article');article.className='equation-card';
  const title=document.createElement('h4');title.textContent=methodDisplayText(equation.title);
  const note=document.createElement('p');note.textContent=methodDisplayText(equation.note);
  article.append(title,equationNode(equation.tex),note);parent.append(article);
 }
 const variables=[
  [String.raw`r\in\{M,D\}`,'模型角色，M 为主模型，D 为草稿模型'],
  [String.raw`a\in\{H,C,S\}`,'层类别，分别对应 HCA、CSA、SWA'],
  [String.raw`s,\ t`,'源实测配置与目标配置'],
  [String.raw`K,\ N,\ B`,'每 token 激活专家数、节点数、每 DP Batch Size'],
  [String.raw`N_t,\ R_{\mathrm{node}},\ EP_{\mathrm{cfg}}`,'目标 EP 组节点数、每节点参与 Rank 数、归档目标 EP'],
  [String.raw`EP_s,\ EP_t,\ \ell`,'源 / 目标 EP 规模，以及通信份额模型的本地基数'],
  [String.raw`DP_t,\ N_{\mathrm{dev},t}`,'目标 DP 副本数与目标物理卡数'],
  [String.raw`W,\ G,\ D,\ C`,'单层区间、路由 GMM、Dispatch、Combine 耗时'],
  [String.raw`L_t,\ n_H,\ n_C,\ n_D`,'目标主模型深度，以及 HCA、CSA、草稿层数'],
  [String.raw`g,\ U,\ R`,'层间衔接、轮次剩余区间、完整周期'],
  [String.raw`N_{\mathrm{eff}}`,'每请求每轮有效新 token 配置值，含 bonus']
 ];
 const list=document.getElementById('equationVariables');
 for(const [symbol,description] of variables){const item=document.createElement('div');const text=document.createElement('p');text.textContent=description;item.append(equationNode(symbol,true),text);list.append(item);}
}
