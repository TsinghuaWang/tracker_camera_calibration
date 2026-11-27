#!/usr/bin/env python3
"""Add reversible, page-specific data dictionaries; never alter original scripts/plot payloads."""
import argparse,base64,hashlib,html,json,os,re,shutil,zlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
START='<!-- report-data-explanation:v1:start -->';END='<!-- report-data-explanation:v1:end -->'
PAT=re.compile(re.escape(START)+r'.*?'+re.escape(END),re.S)
STYLE='<style>.data-guide{font:15px/1.75 system-ui;color:#24354a;background:#f5f9ff;border:1px solid #b9cbe0;border-radius:8px;margin:18px 12px;padding:16px 20px;overflow:auto}.data-guide h2,.data-guide h3{margin:8px 0}.data-guide table{border-collapse:collapse;width:100%;font:inherit}.data-guide th,.data-guide td{border:1px solid #ccd8e7;padding:7px;vertical-align:top;text-align:left}.data-guide th{background:#e7eff8}.data-guide code{white-space:normal}.data-guide details{margin:8px 0}.data-guide summary{cursor:pointer;font-weight:600}</style>'
E=lambda x:html.escape(str(x))
def sha(s):return hashlib.sha256(s if isinstance(s,bytes) else s.encode()).hexdigest()
def original(s):return PAT.sub('',s)
def scripts(s):return re.findall(r'<script\b[^>]*>.*?</script>',s,re.S|re.I)
def plain(s):return html.unescape(re.sub('<[^>]+>',' ',re.sub(r'<script\b[^>]*>.*?</script>','',s,flags=re.S|re.I)))
def plots(s):
 ans=[];d=json.JSONDecoder()
 for m in re.finditer(r'Plotly\.newPlot\s*\(',s):
  try:
   pos=m.end()
   def get(pos):
    while s[pos].isspace() or s[pos]==',':pos+=1
    value,n=d.raw_decode(s,pos);return value,n
   ident,pos=get(pos);data,pos=get(pos);layout,pos=get(pos)
   if isinstance(ident,str) and isinstance(data,list) and isinstance(layout,dict):ans.append((ident,data,layout))
  except (ValueError,TypeError,IndexError):pass
 return ans

def table(rows):return '<table><tr><th>数据/指标</th><th>含义、算法和读法</th></tr>'+''.join('<tr><td>'+E(k)+'</td><td>'+v+'</td></tr>' for k,v in rows)+'</table>'

def context(path):
 s=str(path.relative_to(ROOT));parts=path.parts;date=next((x for x in parts if re.fullmatch(r'20\d\d-\d\d-\d\d',x)),None)
 camera=next((re.fullmatch(r'(C[1-8])(?:-\d+)?',x).group(1) for x in parts if re.fullmatch(r'(C[1-8])(?:-\d+)?',x)),None)
 return s,date,camera

def reference(path,s):
 name=str(path).lower()
 if path.parent==ROOT/'results/手眼标定结果':return '本页将已选外参的相机光学原点与三轴完全对齐，以T_camera_tracker=inverse(T_tracker_camera)绘制各自Tracker本体。位置p=-Rᵀt，三轴朝向Rᵀ；毫米坐标来自已选均值的逆矩阵，不是Standing/Raw或基站轨迹。不同相机是不同装配，未在相机之间估计定位方差。'
 if 'tracker_playback' in name:return '本页为Tracker时间回放：原始完整采样按各轮自身相对秒播放，所有累计路径保留实际采样和失效断线。当前粗三轴来自当前源样本旋转，淡三轴为历史采样；中段均值编号点仅作位置参考。多轮t=0是各自采集起点，不是绝对同步或关键点配准；动态显示不重算手眼或补造失效姿态。'
 if 'frame_origin_audit' in name:return '本页为独立坐标原点调查：直接检查原始raw_to_standing_before/after，以及A站在Raw/Standing中的完整位姿。原点取平移、朝向取旋转；同原点不等于同三轴。图中的恒定A系和同一Raw输入换系仅为不变性对照，不替代主版逐样本inverse(S_raw)G_raw。顺序API返回差不当作世界系原点漂移或静止重复性。'
 if 'handeye_world' in name:
  frame='Standing' if '/standing/' in name else 'Raw' if '/raw/' in name else 'Standing / Raw'
  return f'本页以原生{frame}世界←Tracker位姿构造相对运动，直接在原中段窗口对对应有效采样求平移/SO(3)均值，不乘station逆矩阵。输出仍为相机→Tracker的X=T_tracker_camera；固定Tracker/相机空间图表达的是传感器外参，不是世界轨迹。每轮独立求解，缺失/退化保留。站参考主结果保持逐样本inverse(S_raw)G_raw。'
 if path.name=='handeye_camera.html' and 'handeye_world/' in s:return '本页对照各基站参考、原生Standing及原生Raw的独立手眼结果。站参考逐样本inverse(S_raw)G_raw再平均，世界参考直接平均对应原生Tracker位姿；各自按实际有效样本。所有外参都统一表示camera→tracker，不把输入参考系当作输出外参坐标系。'
 if 'station_tracker_timing' in name:return '本页是独立时间关联调查：主分析使用原生Raw Tracker位置步长；Standing单独复核。基站间使用完整inverse(S_A)S_B的平移/旋转变化；站参考Tracker的inverse(S)G只作派生量诊断，不用共用变量制造相关。不重算手眼外参。'
 if 'standing_subtraction' in name:return '本页是<strong>仅减位置的对照副本</strong>：p=p_standing_tracker−p_standing_station；坐标轴仍是standing轴。它没有乘R_stationᵀ，不能称为基站本体坐标。'
 if 'switching' in name:return '本页是<strong>基站跳变切换副本</strong>：正常使用A站；仅单侧跳变且另一站稳定时，用跳变前估计的完整刚体关系把另一站结果转换回统一参考。共同跳变和缺失保留；不是四站平均或自动修正真值。'
 if 'midpoint' in name:return '本页使用<strong>A/B两站中间坐标系</strong>：p_M=(p_A+p_B)/2；R_M=R_A Exp[½Log(R_AᵀR_B)]，取最短旋转中点；H=inv(T_world_M)T_world_tracker。关键帧沿用已保存的站窗口均值与中点构造，完整轨迹按逐样本构造；两者平均顺序不同，不能互换。'
 if 'standing_mean' in name or 'standing_first12' in name:return '本页为<strong>standing分别平均副本</strong>：同一静止窗口分别平均tracker和station的平移/SO(3)旋转，再计算H_i=inv(mean(S_i))mean(G_i)。完整轨迹仍逐样本inv(S(t))G(t)。它与主版本“先变换再平均”有区别。'
 if 'coordinate_frame_consistency' in name:return '本页同时比较多种参考表达：raw/standing原样、A/B完整inv(S)G、只减位置、冻结站等。每种表达必须按图例区别；固定左乘不会改变欧氏距离，逐时刻站更新可以改变相对轨迹。所有方法使用相同有效窗口交集；冻结和相减仅为对照。'
 if 'tracker_world' in name or 'station_world' in name or 'tracking_frame_audit' in name:return 'raw/standing视图直接读取相应原始字段，设备矩阵均为“设备本体→命名世界系”。station参考视图使用同一记录H=inv(T_raw_station)T_raw_tracker。图中station原点位置为矩阵平移，朝向为矩阵旋转；不能由站间估计变化直接认定实体移动。'
 if 'tracker_raw' in name or 'handeye_raw' in name or 'raw' in path.name.lower():return '这是历史raw参考结果：直接使用记录的世界←tracker位姿构造运动；不是逐时刻基站参考。请按本页原说明区分raw与standing，不将它与站参考副本混为同一次求解。'
 return '基站参考的完整变换为H(t)=inv(S(t))G(t)：S为世界←station，G为同一记录的世界←tracker；平移p_local=R_Sᵀ(p_G−p_S)。主版本先逐样本变换再平均窗口；raw/standing若在同页单独标出，则直接使用相应世界字段。固定tracker/camera外参图的坐标则由各自固定的传感器定义。'

GLOSS=[
('协方差 / 方差 / 三轴标准差','对本图选定的一组位置p_i，均值μ=Σp_i/n，C=Σ(p_i−μ)(p_i−μ)ᵀ/(n−1)。C单位mm²；对角是varX/Y/Z，非对角表示两个方向共同变化；σX/Y/Z=√diag(C)，单位mm。n小于2时不能估计样本方差。'),
('三维综合标准差 σ3D','σ3D=√trace(C)=√(varX+varY+varZ)，单位mm，应不小于任一轴标准差。它不是三轴标准差的平均，也不是位置误差真值。'),
('轮内 / 窗口内波动','同一轮停在某关键位置时，中段窗口里的全部有效采样相对<strong>本轮自己的窗口均值</strong>的偏差。描述短时抖动，不包含轮间平均位置的偏移。去均值后跨轮合并C_within=Σ(n_r−1)C_r/Σ(n_r−1)，不是将各轮标准差直接平均。'),
('跨轮关键点波动','同号关键点k，每轮先取中段均值μ_rk，再对这些均值求协方差，分母有效轮数R_k−1，每轮一个点、等权。缺失轮次不补位。它包含重复执行、跟踪/参考估计和真实位置变化；与窗口内抖动不同。'),
('全部采样混合统计','把有效时刻位置直接合并后求协方差；包含轮内和轮间变化，较长记录权重大。不能将该结果当成只反映短时噪声的轮内方差。'),
('位置重复性RMS / 半径RMS','跨轮外参位置RMS=√[Σ||t_r−mean(t)||²/R]，分母R；若是窗口半径RMS则对窗口采样、分母n。与样本σ3D关系为RMS=√((n−1)/n)σ3D。必须看本页“样本”是轮、关键点还是采样。'),
('旋转均值 / 旋转RMS','旋转在SO(3)上求均值，不直接平均欧拉角。每个旋转相对均值的最短角θ_i=||Log(R_meanᵀR_i)||，换算成°；旋转RMS=√mean(θ_i²)。'),
('P95 / median / max / 极差','先明确误差或距离样本集合，再取95%分位数（默认线性插值）、中位数、最大值；极差=max−min。P95不是方差也不是95%置信区间；极差对少量跳变敏感。'),
('板闭合平移/旋转','每轮计算Y_i=H_i X C_i，其中X=T_tracker_camera，C_i=T_camera_board；板在该轮内固定，Y_i应相同。对比本轮固定板参考位姿：普通方法用该轮均值，绝对位姿联合优化页用联合估计的Z。平移误差为板原点距离×1000 mm，旋转误差为最短角°；P95取该轮有效帧误差的95%分位。机械臂—tracker的对应闭合为E_i X inv(H_i)=T_base_station，是固定站一致性而非板位姿。均为拟合内残差，不是绝对外参误差。'),
('留一检查 / LOO','每次去掉一个关键帧，用其余有效帧重新求解，再评估被留出帧的板一致性；不是复用全数据解重新算一次残差。汇总只针对成功检查，退化失败须保留记录。'),
('重投影 / PnP RMS','角点观测u_j与由板3D点、该帧位姿和匹配的相机模型投影得到的û_j之间，e_j=||u_j−û_j||，单位px；RMS=√mean(e_j²)。原鱼眼图用原K/D，矫正图用新针孔内参且D=0；不是毫米位置误差。'),
('AX=XB残差 / 运动对数','N个有效位姿的全部两两运动有N(N−1)/2对；相邻边为N−1。它们由同一组位姿生成、相关，不是这么多次独立实验。残差变换可写inv(A_ij X)X B_ij，报告其平移范数mm和最短旋转角°。'),
('条件数 / rank / 奇异值','解算系统的最大/最小奇异值比衡量对扰动的敏感性，rank判断是否具备足够运动激励；不同轴向旋转不足等退化会使参数不稳定。条件数不是单位为mm的误差。'),
('station相对位置 / 站间距离','T_A_B=inv(T_world_A)T_world_B；其平移是在A本体轴下的B原点位置，协方差统计该三维向量。站间距离d=||p_A_B||，距离方差只反映长度变化，不能代替三维向量方差。共同世界刚体变换不会改变T_A_B或d。'),
('时间 / 同步offset / correlation','视频PTS与tracker记录相对秒分别计时；t_tracker=t_video+offset。通过运动速度信号相关性估计每轮常数偏移；相关系数是匹配程度，不是曝光级同步精度。静止窗口减少时间误差影响。'),
('剔除 / 缺失 / 有效帧','缺失是没有可靠配对观测，不能用无效矩阵、零位置或插值填补。筛选副本才按其已保存删帧/轮次规则剔除；主版本不根据残差自动删异常轮。有效帧数决定实际约束数及统计分母。'),
('四元数 / 矩阵 / 平移单位','T_a_b把b系点变到a系：p_a=R_a_b p_b+t_a_b。齐次矩阵左上3×3是旋转、最后一列前三项是b原点在a中的位置，矩阵平移m；图和位置统计通常mm，四元数顺序xyzw。逆变换平移为−Rᵀt，不能只改符号。')]

def semantics(path,s):
 rel,date,cam=context(path);name=rel.lower();text=plain(s);cards=[]
 cards.append(('本页坐标口径',reference(path,s)))
 if rel=='results/手眼标定结果/index.html':
  cards.extend([('每点与样本集合','每个彩色点是该相机已选五轮等权平均外参求逆后的Tracker原点，一个相机一份均值。黑色点为共享相机光学原点。不同颜色/图例是相机编号，不是轮次或关键点。'),('三轴、虚线与统计','红绿蓝短箭头为Tracker本体正向XYZ；相机轴也按RGB区分，箭头端点只示意朝向。连接虚线为安装偏移示意，不是轨迹或残差。本页未将不同相机的安装位置合并求标准差，也不将轴长解释为实物尺寸或精度。')])
 if 'station_tracker_timing' in name:cards.extend([('时间事件与范围','本页所选批次及控制记录以来源清单为准；原采集按poses哈希及Tracker序列号去重，控制单列，不与其他测试组混合。所有设备严格200。Tracker步长阈值5mm，端点须处于同一视频静止段（两端裁0.35s）；站间更新阈值1mm或0.05°，原生dt≤50ms，事件簇间隔150ms。'),('完整观测与延迟','Tracker静止事件起点±50/200/500ms内查找同轮站间更新，站更新可以落在静止段前后；整个站时间窗必须连续有效。缺观测标不可判定，不当作无更新。Δt=tTracker−tStation，正值为站先，负值为Tracker先；API/采样时刻不等于内部估计或硬件曝光时刻。'),('相关性计算与对照','事件重合比例分母为可判定Tracker事件簇；同时比较邻近站更新时间暴露比例、事件率及每轮每个静止块内循环错位2000次的经验对照。不是对XYZ直接算相关，也不把基站参考Tracker与S的代数耦合当因果。运动段与失效恢复另计。')])
 if cam:cards.append(('数据身份',f'本页路径所属相机：{E(cam)}；批次：{E(date or "以原页数据分组为准")}。相机编号不是硬件序列号。轮次以图例/选择器/来源表为准；同页多种方法不当作多轮独立采集。'))
 if 'first12' in name:cards.append(('拟合与留出','仅原编号1–12参与拟合；每轮有效数N决定运动边数。13–19若有误差图，是未参与拟合的留出检验，不是本轮拟合残差。'))
 if 'adjacent' in name:cards.append(('相邻边副本','时间顺序有效帧仅用相邻N−1对AX=XB；19帧齐全才是18对，删帧后按实际N。与全部两两运动副本的输入和边集须分别比较。'))
 if 'absolute19' in name:cards.append(('绝对位姿联合优化','每轮联合估计X和板位姿Z：min Σ||Log(Z⁻¹ H_i X C_i)||²_Ω。完整SE(3)对数是[ρ,φ]，ρ=J_left(φ)⁻¹t；平移尺度1 mm、旋转尺度0.1°归一化，线性平方损失。权重是人为尺度，不是测得噪声协方差。初值取先前每轮Park结果；全部19帧参与，不将13–19称留出。目标函数是无量纲，日志评估次数包含数值求导调用，不是优化迭代数。'))
 if 'opencv5' in name:cards.append(('五种OpenCV方法','Tsai、Park、Horaud、Andreff、Daniilidis对同19帧分别独立求解，无非线性初值。方法差异/尺度敏感性检查不是新增观测。Tsai可能内部筛掉部分运动对；m/mm尺度对照先将输出还原m再比较。首要解使用m输入，不能将最佳重复性当真值最准确。'))
 if 'filtered' in name:cards.append(('筛选副本的样本','本页仅在其保存的删除规则与保留名单下统计，包含删跳变帧或整体偏移轮次。不要与保留全部轮次的主结果直接混用样本数；删除前/后图分别对应不同有效集合。'))
 if 'robot' in name or 'robot' in text.lower() or '机械臂' in text:
  cards.append(('机械臂预测与匹配','机械臂反馈来源以本页记录为准。'+'先逐轮求X=T_end_tracker，对旋转SO(3)平均、平移算术平均得到X_mean。预测P_r(t)=T_base_end,r(t) X_mean。将同号tracker中段均值作为目标，按图中统一/逐轮口径求位置刚体最小二乘Q（或Q_r）：minΣ||Q p_pred−p_observed||²，不缩放。配准后RMS/P95为拟合点距离，不是独立精度。实线/虚线和关键点符号以图例为准，两条原生时间曲线不意味着硬件同步。'))
 if 'tracker_keypoint_std' in name:cards.append(('上下两张图的每个点','横轴是本批每轮关键点编号（实际数量见轴及配置），不是轮次；每条线为raw/standing或某基站参考。上图：对该编号在本组各轮中的有效中段均值算σ3D，每轮一个点，分母有效轮数−1。下图：该编号在各轮停留窗口先分别去均值，合并窗口内协方差再开方，表示短时抖动，不包含不同轮均值偏移。有效轮数因缺失而不同，见悬停或数据表。'))
 if 'tracker_keypoint_scatter' in name:cards.append(('每个散点与右侧柱','每个散点是一轮所选同号关键点的中段位置均值，不是窗口中每一帧。默认减该编号跨轮均值，只平移显示、不改变方差；可取消查看原坐标。右柱σX/Y/Z及σ3D是这些轮均值的样本标准差。'))
 if 'tracker_midpoint_scatter' in name:cards.append(('每个散点与时间曲线','每个散点是同一轮、同一关键点停留中段的一条有效tracker原始采样（通常约0.5秒、约30条，实际以裁剪窗口为准）。颜色是窗口相对时间；右图XYZ随tracker时间变化。减窗口均值只为放大抖动，不是跨轮配准；缺失窗口没有点。'))
 if 'robot' in name and 'C2' in str(path):cards.append(('统一匹配与本轮匹配必须区分','总览中的统一刚体匹配用汇集关键点求一个Q，保留跨轮整体偏移；若子图/图例写“本轮静止点对齐”，则每轮分别求Q_r，只评估该轮轨迹形状，不能从该图推断跨轮位置重复性。最小误差匹配使用了这些关键点，不是外部真值验证。'))
 if 'camera_board' in name:cards.append(('本页每个相机散点','点=某一轮、所选同号关键帧的相机光心在本轮标定板本体坐标中的位置。T_board_camera=inv(T_camera_board_PnP)，p=−R_camera_boardᵀ t_camera_board×1000 mm。不经过tracker外参。本组同号有效轮次点求样本协方差，分母有效轮数−1；固定条件见本批确认，板跨轮固定时仍包含机器人重复定位与PnP波动，不是绝对精度或纯相机测量噪声。'))
 elif 'camera_position_scatter' in name:cards.append(('旧补充页：相机位置的两种含义','左图为每轮X=T_tracker_camera的平移，即相机原点在固定tracker中的位置；右图为所选站下H_keyframe X_run的平移，即相机原点在station中的位置。二者均不是“相机相对标定板”，后者应另看camera_board_scatter页。不要混用两类方差。'))
 elif 'tracker_fixed' in name or 'camera_fixed' in name:cards.append(('固定坐标系后的空间位姿图','固定tracker图绘制每轮X=T_tracker_camera；每个相机坐标系原点就是t_X。固定camera图绘制X⁻¹=T_camera_tracker，原点为−R_Xᵀt_X。XYZ短轴表示朝向，只为可视化按显示长度缩放，不是相机/支架的物理尺寸；同轮XYZ轴不是三个独立位置。'))
 if any(k in name for k in ['trajectory','trajectories','keyframes','tracker_three_frames','pose_changes','tracker_four_stations']):cards.append(('轨迹、关键点、起止','完整轨迹：按该坐标系有效采样的时间顺序连接；无效处/大采样间隔断线。关键点图：每次停留中段窗口的均值，编号是停留位置顺序；1→…→N的连接只是示意，不等于真实运动路径，不应自动N→1成环。S/E是采集起始/返回，重复位置仍是两个时刻。颜色通常区分轮次或参考表达，具体看图例。'))
 if 'pose_changes' in name:cards.append(('相对起始的位姿变化','ΔT(t)=inv(H_0)H(t)，相对第一个有效tracker姿态表达；平移是当前原点在初始tracker轴下的位置，旋转为最短相对旋转角。不是相邻每两帧的速度，也不是外参波动。'))
 if 'tracker_world' in name:cards.append(('基站标记与朝向','本页基站标记选每轮tracker及本批在线各站raw/standing共同有效的首条记录，站轴显示长度150 mm；不是整轮时间平均。默认隐藏的“基站记录位置曲线”是整轮有效位置历史；点击图例显示。默认站参考窗中参考站应在原点且轴为单位旋转。'))
 if 'id="world-frame-markers-guide"' in s:cards.append(('世界坐标原点与正向轴','黑色菱形O表示本窗口命名坐标系的(0,0,0) mm；红色+X、绿色+Y、蓝色+Z箭头从原点出发，轴长300 mm。基站本体原点另标序列号及O，其150 mm短轴由记录旋转给出。轮次筛选只作用于设备轨迹和基站标记，世界原点及三轴持续显示；可用图例单独控制。初始视野包含原点，显示范围扩展不改变测量坐标。'))
 if 'id="tracker-keyframe-axes-guide"' in s:cards.append(('关键帧处的Tracker本体三轴','每组短三轴的原点是现有关键点p；红+X_T、绿+Y_T、蓝+Z_T的方向为该点Tracker位姿旋转矩阵R的三列，轴端=p+L·R[:,j]，默认L=40 mm，可调10–120 mm。观测旋转取与关键点一致的静止窗口SO(3)均值/已保存站参考位姿；机械臂预测轴由已保存Q E X_mean得到。三轴随轮次/图例筛选同步显示，可单独开关或选择关键点。它们与世界原点300mm轴、station本体轴不同；S/E仅是额外检查姿态，缺失不补造，不改变手眼输入。'))
 if 'station_relative_variance' in name:cards.append(('站对方差的三种口径','所有有效采样混合：分母N−1，长轮次权重大；轮内合并：各轮减自己的均值后按Σ(n_r−1)合并；跨轮平均位置：每轮一个相对位置均值，各轮等权，分母R−1。向量均在参考站本体轴下；反向站对的协方差不是简单交换标签。距离标准差对||p||统计，与三维标准差不同。'))
 if 'station_world_drift' in name:cards.append(('刚体共同变化解释量','以第01轮四站平均位置为基准，对每轮拟合最佳刚体Q，比较拟合前/后位置RMS；解释率=1−Σ||残差||²/Σ||原始位移||²，是这组拟合数据的平方位移减少比例，不是“这么多百分比误差确定由漂移造成”。Pearson相关系数只描述共同变化；恒零站位置的相关系数无定义。同期站间距离变化无法由共同世界刚体变换解释。'))
 if 'coordinate_frame_consistency' in name or 'trajectory_diagnostics' in name:cards.append(('跨轮同号点距离 / 形状检验','对每对轮次r<s及两轮均有效的关键点k，d_rsk=||p_rk−p_sk||×1000，跨轮距离P95/RMS由这些d汇总；不是每帧瞬时抖动。形状留一：其余关键点拟合刚体，再预测留出点距离。轮对距离彼此相关，不当作独立实验数量。'))
 if 'window_detail' in name or '/keyframe_variance/' in name:cards.append(('中点窗口的两种参照','dynamic_midpoint直接统计每时刻中点系下的位置H(t)；fixed_window_midpoint将同一批采样统一表达在该窗口的一个平均中点系中，消除窗口内参考更新，属于诊断对照。两种“减均值”各自使用自己的位置均值，不能把它们混为同一个抖动值。'))
 return cards

def metric_rows(s,path):
 text=(plain(s)+' '+str(path)).lower();rows=[]
 # Every page gets essentials; specialized metrics appear only when present in labels/tables or relevant family.
 for k,v in GLOSS:
  if k in ['四元数 / 矩阵 / 平移单位','P95 / median / max / 极差']:rows.append((k,v));continue
  tests={'协方差 / 方差 / 三轴标准差':['方差','cov','variance','std'], '三维综合标准差 σ3D':['标准差','std','scatter','variance'],'轮内 / 窗口内波动':['轮内','window','窗口','midpoint','keypoint'], '跨轮关键点波动':['跨轮','keypoint','关键点','variance'],'全部采样混合统计':['混合','all_samples','relative_variance'], '位置重复性RMS / 半径RMS':['rms','重复性','handeye','tracker_fixed','camera_fixed'],'旋转均值 / 旋转RMS':['旋转','rotation','handeye','tracker_fixed','camera_fixed'],'板闭合平移/旋转':['闭合','closure','handeye','index_pipeline'],'留一检查 / LOO':['留一','loo','handeye','index_pipeline'],'重投影 / PnP RMS':['重投影','pnp','reprojection','camera_board','runs/'],'AX=XB残差 / 运动对数':['ax','运动对','handeye','约束'],'条件数 / rank / 奇异值':['condition','rank','奇异','条件数'],'station相对位置 / 站间距离':['station','基站','tracker'],'时间 / 同步offset / correlation':['时间','sync','同步','offset','correlation'],'剔除 / 缺失 / 有效帧':['missing','缺失','filtered','有效帧']}
  if any(t in text for t in tests.get(k,[])):rows.append((k,v))
 return rows

def axis_title(a):
 v=a.get('title',{}) if isinstance(a,dict) else {};return v.get('text','') if isinstance(v,dict) else str(v)
def trace_role(trace,path):
 name=str(trace.get('name',''));t=name.lower();mode=trace.get('mode','');kind=trace.get('type','scatter');pname=str(path).lower()
 if path.parent==ROOT/'results/手眼标定结果':return '共享相机光学坐标系下的已选平均安装位姿：彩色点/图例对应相机；RGB短轴为本体朝向、轴端不是观测样本；连接线仅表示原点偏移。'
 if 'heatmap'==kind:return '矩阵格子：横纵轴类别的该指标数值；颜色不是位置，空格为无有效值。'
 if '基站记录' in name:return '整轮该站的有效位置历史；默认隐藏时点击图例显示；不等于实体移动轨迹。'
 if '基站' in name or 'station' in t and ('原点' in name or 'axes' in t):return '基站原点/本体XYZ短轴，原点取本页声明的参考时刻；轴端点不是采样点。'
 if '原点' in name or '固定轴' in name:return '固定参考原点或示意轴；不是待估计的移动传感器位置样本。'
 if '均值' in name or 'mean' in t:
  if 'robot' in t or '机械臂' in name:return '机械臂反馈经平均末端—tracker外参映射后的位置；是否另做逐轮配准看图例。'
  return '本页同类位姿或位置的均值参考；平移算术均值，旋转SO(3)均值。不是新增一次实验。'
 if any(x in t for x in ['start','end','s起始','e结束','s/e']):return '起始/返回检查位置；不计入中途关键点或标定帧集合。'
 if '关键' in name or 'keyframe' in t:return '同编号停留窗口的位置均值/预测关键点；编号表示停留位置，缺失不补位。'
 if 'residual' in t or '残差' in name:return '观测与模型预测之差（或两点间残差连接线）；误差范数单位看指标。'
 if 'robot' in t or '机械臂' in name:return '实际机械臂反馈经手眼外参及声明的刚体配准映射的预测轨迹/位置，不是另一条tracker测量。'
 if 'std' in t or '标准差' in name or '轮内' in name:return '标准差统计值：本页声明的采样集合先中心化求协方差，再开方；不是一条空间轨迹。'
 if 'tracker_fixed' in pname or 'camera_fixed' in pname:return '一轮或一种方法的传感器相对位姿：原点是外参平移，XYZ轴短线只表达旋转朝向。'
 if 'markers' in mode and 'lines' not in mode:return '散点：具体采样单位由本页专门说明确定（单条窗口采样、每轮均值或每轮外参）；不能将点数直接当轮数。'
 if kind=='bar':return '横轴类别对应的一个统计值，值的样本集合和公式见本页指标字典。'
 if kind=='scatter3d':return '该图例数据组在所选参考系的原生位置曲线；若是带XYZ轴的短线则只表示位姿朝向。'
 return '横轴类别/时间对应的指标值；图名决定是位置、旋转、误差还是统计量。'


def image_card(src,alt):
 name=src.rsplit('/',1)[-1].lower();desc=''
 if 'synchron' in name:desc='同步图：视频运动速度信号与tracker运动速度信号在估计offset后比较；横轴相对秒，offset由相关性匹配得到，相关系数不是曝光级同步精度。静止段/选帧标记用于确定实际中段窗口。'
 elif 'keyframes_original' in name:desc='原始关键帧拼图：每格是一轮的一个所选视频帧，编号对应静止位置顺序；不是时间平均图像。原始畸变未在这张拼图中去除。'
 elif 'keyframes_rectified' in name:desc='矫正关键帧拼图：由对应相机鱼眼K/D对所选帧重映射，配套新针孔内参、D=0；不能再用原鱼眼D解算该矫正图。'
 elif 'pair_residual' in name:desc='运动对误差矩阵：行/列为一对关键帧编号；由A_ij X与X B_ij的相对变换求平移范数mm、旋转最短角°。空白/缺失不是零；两两运动对彼此相关。'
 elif 'quality' in name or 'diagnostic' in name:desc='质量/诊断各面板按标题分别读：重投影RMS单位px；板闭合平移单位mm、旋转单位°；留一为去掉该帧重拟合后的留出误差；条件数无位置单位。面板横轴若为关键帧编号不是轮次。'
 elif 'fluctuation' in name or 'repeatability' in name:desc='重复性/外参变化图：位置分量是各轮外参平移或相对均值之差，mm；旋转是相对SO(3)均值的最短角，°；板闭合P95面板为该轮有效关键帧闭合误差分位数。横轴轮次与关键点编号按各子图标题区别，RMS不是绝对精度。'
 elif 'camera_pose' in name:desc='该轮相机在本轮标定板坐标系中的PnP位姿：T_board_camera=inv(T_camera_board)。坐标原点是板定义原点；每组XYZ短轴表示一个关键帧相机姿态，短轴长度仅为显示。'
 elif 'timeseries' in name:desc='位姿时间序列：横轴是原生相对时间s；平移分量单位按轴标读取，旋转曲线表示朝向或相对参考的旋转量。无效记录断开，时间不等于视频曝光同步时刻。'
 elif 'trajectory' in name or 'trajectories' in name:desc='轨迹空间图：完整采样曲线与关键帧均值标记分开；XYZ位置在本页声明的参考系中。S/E是起始/返回；仅连接关键点的折线是位置顺序示意，不是完整实测运动路径。'
 elif 'window_std' in name or 'within_vs_cross' in name:desc='短时抖动与跨轮重复性必须分开：窗口内每轮先减自己均值；跨轮只取每轮一个中段均值。热图行列按轮次/关键点标题，色值为标准差mm；方差则为mm²。'
 elif 'closure' in name:desc='每轮Y_i=H_i X C_i相对本轮平均板位姿的原点距离mm/最短角°；前后对照使用图名指定的输入或算法。不是已知真值外参误差。'
 elif 'geometry' in name:desc='基站相对几何：同一时刻inv(S_A)S_B的位置/旋转或其变化；站间距离等于相对平移长度。世界共同刚体变换不会改变该量。'
 elif 'comparison' in name or 'deviation' in name or 'jump' in name:desc='对比/偏差图按每个子图标题区分参考表达、方法、删选前后或关键点；位置差范数为mm，旋转差为°，统计样本和是否配准见本页专门说明。不能将不同数据集合的P95误当同一个量。'
 else:desc='本静态图的每个面板按原标题和轴单位读数；空间位置、旋转、重投影及统计量定义见本页指标字典。它与交互图同属本页声明的数据集合；嵌入式图不能仅凭像素距离当成毫米。'
 return START+'<aside class="data-guide"><h3>静态图说明：'+E(alt or (src.rsplit('/',1)[-1] if not src.startswith('data:') else '嵌入图'))+'</h3><p>'+desc+'</p></aside>'+END

def plot_card(path,ident,data,layout,i):
 title=layout.get('title',{});title=title.get('text','') if isinstance(title,dict) else str(title);annotations=[a.get('text','') for a in layout.get('annotations',[]) if a.get('text')];kinds=sorted(set(d.get('type','scatter') for d in data));names=list(dict.fromkeys(str(d.get('name','')) for d in data if d.get('name')));rows=[]
 rows.append(('图名 / 子图',E(title or '本页原图')+('<br>'+E('；'.join(annotations[:12])) if annotations else '')))
 axes=[]
 for key,a in layout.items():
  if key.startswith(('xaxis','yaxis')) and isinstance(a,dict):
   t=axis_title(a)
   if t:axes.append(key+'：'+t)
  if key.startswith('scene') and isinstance(a,dict):
   axes.extend(key+'.'+axis+'：'+axis_title(a.get(axis,{})) for axis in ['xaxis','yaxis','zaxis'] if axis_title(a.get(axis,{})))
 rows.append(('坐标轴 / 单位',E('；'.join(axes)) if axes else '原图未提供完整轴标题。3D位置按本页坐标口径读XYZ；轮次/关键点横轴必须结合图名和选择器区分，不能按点数猜轮数。时间为s、位置图为mm、旋转为°、重投影为px、方差为mm²；若原图显式写其他单位，以原图为准。'))
 rows.append(('颜色 / 线 / 标记',E('；'.join(names[:16]))+('（其余见原图图例）' if len(names)>16 else '') if names else '本图没有命名图例，按原轴标题、颜色条和页面指标定义读取。'))
 roles=list(dict.fromkeys((str(t.get('name') or '未命名轨迹'),trace_role(t,path)) for t in data))
 rows.append(('图例数据的逐项含义','<details><summary>展开全部图例/轨迹说明（含默认隐藏组）</summary>'+table(roles)+'</details>'))
 if any(k in kinds for k in ['scatter3d','surface','mesh3d','cone']):rows.append(('三维图上的一个点','坐标轴短线的端点表示朝向，不是新增采样。连续轨迹上的点是原生有效采样；带关键点编号的标记是静止窗口均值；外参图的每组坐标轴表示一轮求解；具体类别由上方本页说明及图例区分。XYZ坐标属于所选参考系，不能把不同参考系的坐标直接相减。'))
 if 'heatmap' in kinds:rows.append(('热图格子 / 颜色条','一个格子对应横纵轴标识的组合，颜色是该格指标数值，不是点的空间坐标。关键帧误差热图通常行=轮次、列=关键点；运动对矩阵行/列为两个关键点编号。颜色条单位继承指标，缺失留空不算零。'))
 if any(k in kinds for k in ['bar','scatter']):rows.append(('二维数据点 / 柱','每个点/柱对应横轴编号或类别的一个统计值；编号是轮次还是关键点由图名决定。RMS、P95、标准差的样本集合不同，不可因单位同为mm就混用。折线只是连接类别，不能读作传感器的真实空间运动。'))
 return START+'<aside class="data-guide"><h3>图'+str(i)+'的数据含义</h3>'+table(rows)+'</aside>'+END


def annotate_file(path,backup=True):
 raw=path.read_bytes().decode('utf-8');clean=original(raw);rel=path.relative_to(ROOT);
 prior=ROOT/'.cache/html_explanation_backups'/rel
 if prior.exists():
  pristine=prior.read_bytes().decode('utf-8')
  if pristine.replace('\r\n','\n')==clean.replace('\r\n','\n'):clean=pristine
 cards=semantics(path,clean);parsed=plots(clean);metrics=metric_rows(clean,path)
 panel=START+STYLE+'<aside class="data-guide" id="page-data-guide"><h2>本页数据怎么读、怎么算</h2>'+table(cards)+'<details><summary>指标计算公式与统计口径（点击展开）</summary>'+table(metrics)+'</details><p>读图顺序：先选参考坐标系和数据组，再看轮次/关键点编号，最后看指标及单位。未对缺失样本插值；有明确筛选/切换/配准的副本按本页口径，不把历史结果误称主版本。</p></aside>'+END
 if 'tracker_playback' in path.parts and path.name=='player.html':
  panel=START+STYLE+'<details><summary>查看回放数据口径与公式</summary>'+panel[len(START+STYLE):-len(END)]+'</details>'+END
 if path.parent==ROOT/'results/手眼标定结果' and path.name=='index.html':
  panel=START+STYLE+'<details><summary>查看坐标变换与数据口径</summary>'+panel[len(START+STYLE):-len(END)]+'</details>'+END
 # Preserve all pre-existing bytes exactly, including original Plotly scripts.
 text=clean;offsets=[]
 for i,(ident,data,layout) in enumerate(parsed,1):
  m=re.search(r'<div\b[^>]*\bid=["\']'+re.escape(ident)+r'["\'][^>]*>',text)
  if m:offsets.append((m.start(),plot_card(path,ident,data,layout,i)))
 for im in re.finditer(r'<img\b[^>]*>',text,re.I):
  src=re.search(r'src=["\']([^"\']+)',im.group());alt=re.search(r'alt=["\']([^"\']+)',im.group())
  if src:offsets.append((im.start(),image_card(src.group(1),alt.group(1) if alt else '')))
 for pos,part in sorted(offsets,reverse=True):text=text[:pos]+part+text[pos:]
 body=re.search(r'<body\b[^>]*>',text,re.I)
 if body:text=text[:body.end()]+panel+text[body.end():]
 else:
  lead=re.search(r'<(?:h[1-6]|main|section|nav|div|p|table)\b',text,re.I)
  at=lead.start() if lead else (re.search(r'<!doctype[^>]*>',text,re.I).end() if re.search(r'<!doctype[^>]*>',text,re.I) else 0)
  text=text[:at]+panel+text[at:]
 assert original(text)==clean
 assert scripts(clean)==scripts(text)
 unchanged=text==raw
 backupfile=None
 if backup:
  backupfile=ROOT/'.cache/html_explanation_backups'/rel
  if backupfile.exists() and original(backupfile.read_bytes().decode('utf-8'))!=clean:
   backupfile=ROOT/'.cache/html_explanation_versions'/sha(clean)/rel
  if not backupfile.exists():backupfile.parent.mkdir(parents=True,exist_ok=True);backupfile.write_bytes(clean.encode('utf-8'))
 path.write_text(text) if not unchanged else None
 return dict(path=str(rel),changed=not unchanged,plots=len(parsed),page_specific_rules=len(cards),metric_definitions=len(metrics),before_sha256=sha(clean),after_sha256=sha(text),original_scripts_unchanged=True,all_original_bytes_recoverable=True,backup=str(backupfile.relative_to(ROOT)) if backupfile else None)

def discover():return sorted(p for folder in ['results','data','old','old-C1','docs','assets'] for p in (ROOT/folder).rglob('*.html') if p.is_file() and 'html_data_guide' not in p.parts)

def write_coverage(records,merge=False):
 out=ROOT/'results/html_data_guide';out.mkdir(exist_ok=True)
 if merge and (out/'coverage.json').exists():
  merged={r['path']:r for r in json.loads((out/'coverage.json').read_text())['records'] if (ROOT/r['path']).exists()}
  merged.update({r['path']:r for r in records});records=[merged[k] for k in sorted(merged)]
 manifest=dict(html_count=len(records),changed_count=sum(r['changed'] for r in records),plot_count=sum(r['plots'] for r in records),script_sha256=sha(Path(__file__).read_bytes()),policy='Only marked additive HTML prose. Original scripts unchanged; stripping markers restores original text; byte backups preserve originals; original files backed up under .cache/html_explanation_backups, including C1 archive. Numeric result files never modified.',records=records)
 (out/'coverage.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
 links=''.join('<tr><td><a href="'+E(os.path.relpath(ROOT/r['path'],out))+'">'+E(r['path'])+'</a></td><td>'+str(r['plots'])+'</td><td>'+str(r.get('page_specific_rules','已存在'))+'</td></tr>' for r in records)
 (out/'index.html').write_text('<!doctype html><meta charset="utf-8">'+STYLE+'<main class="data-guide"><h1>全部HTML指标说明覆盖清单</h1><p>共'+str(len(records))+'页，'+str(manifest['plot_count'])+'个可静态解析图表。每页有坐标与采样口径；可静态解析的图表旁另加读图说明；选择器驱动的动态图按专门页面类别解释。所有原数字、图表脚本、筛选和选择器保持原样。<a href="coverage.json">逐页哈希及备份记录</a></p><table><tr><th>页面</th><th>静态图表数</th><th>专门说明条数</th></tr>'+links+'</table></main>')
 print(json.dumps({k:v for k,v in manifest.items() if k!='records'},ensure_ascii=False),flush=True)
 return manifest

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--root',action='append',help='Optional report directory, default all project report directories');parser.add_argument('--merge',action='store_true',help='Retain unchanged coverage records outside the requested roots');args=parser.parse_args()
 files=sorted(set(f for folder in args.root for f in (ROOT/folder).rglob('*.html') if f.is_file() and 'html_data_guide' not in f.parts)) if args.root else discover();records=[]
 for i,f in enumerate(files):
  records.append(annotate_file(f))
  if (i+1)%40==0:print(i+1,'/',len(files),flush=True)
 write_coverage(records,merge=args.merge)
if __name__=='__main__':main()
