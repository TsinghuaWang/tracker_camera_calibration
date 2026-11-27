"""Explicit reference origins and positive axes for native-world Plotly views."""
import numpy as np
import plotly.graph_objects as go

AXIS_LENGTH_MM = 300.0
DESCRIPTION = ('世界坐标原点以黑色菱形和 O 标签标出，坐标为 (0,0,0) mm；'
               '正向三轴为红色 +X、绿色 +Y、蓝色 +Z，箭头轴长300 mm。'
               'Raw、Standing的原点分别属于各自记录的命名坐标系；'
               '不是额外测得的设备位置。基站本体原点另标站序列号和 O，'
               '其原有短轴长150 mm。世界原点和三轴不随轮次筛选隐藏。')


def add_reference_frames(fig, scene_frames):
    """Decorate one or more scenes without changing any measured coordinates.

    scene_frames maps Plotly scene IDs to Raw/Standing/station names. Existing
    unindexed restyle controls are scoped to their original traces, so arrays
    of per-run visibility cannot cycle onto the newly appended static axes.
    """
    origins = [t for t in fig.data if isinstance(t.meta, dict) and t.meta.get('role') == 'reference_origin']
    if origins:
        for tr in origins:
            tr.textposition = 'top left'
        return fig
    original_count = len(fig.data)
    for menu in fig.layout.updatemenus:
        for button in menu.buttons:
            if button.method == 'restyle' and len(button.args) == 1:
                button.args = (button.args[0], list(range(original_count)))
    for tr in fig.data:
        if tr.type == 'scatter3d' and tr.name and tr.name.startswith('基站 LHB-'):
            tr.mode = 'markers+text'
            tr.text = [tr.name.replace('基站 ', '') + ' · O']
            tr.textposition = 'bottom center'
            tr.textfont = dict(size=11, color=tr.marker.color)
    for scene, frame in scene_frames.items():
        group = 'reference_frame_' + scene
        meta = dict(role='reference_origin', frame=frame)
        fig.add_trace(go.Scatter3d(
            x=[0.0], y=[0.0], z=[0.0], scene=scene,
            mode='markers+text', text=[frame + ' O (0,0,0)'],
            textposition='top left', textfont=dict(size=13, color='#111111'),
            marker=dict(size=7, color='#111111', symbol='diamond'),
            name=frame + ' 原点与三轴（300 mm）', legendgroup=group,
            showlegend=True, visible=True, meta=meta,
            hovertemplate=frame + ' 坐标原点<br>X=0 Y=0 Z=0 mm<extra></extra>'))
        for k, (axis, color) in enumerate(zip('XYZ', ['#d62728', '#2ca02c', '#1f77b4'])):
            end = np.eye(3)[k] * AXIS_LENGTH_MM
            fig.add_trace(go.Scatter3d(
                x=[0.0, end[0]], y=[0.0, end[1]], z=[0.0, end[2]], scene=scene,
                mode='lines+text', text=['', '+' + axis + ' (' + frame + ')'],
                textposition='top center', textfont=dict(color=color, size=13),
                line=dict(color=color, width=7), legendgroup=group,
                showlegend=False, visible=True, name=frame + ' +' + axis,
                meta=dict(role='reference_axis', frame=frame, axis=axis),
                hovertemplate=frame + ' 正向' + axis + '轴 · 长300 mm<extra></extra>'))
            direction = np.eye(3)[k]
            fig.add_trace(go.Cone(
                x=[end[0]], y=[end[1]], z=[end[2]],
                u=[direction[0]], v=[direction[1]], w=[direction[2]],
                scene=scene, anchor='tip', sizemode='absolute', sizeref=35,
                colorscale=[[0, color], [1, color]], showscale=False,
                legendgroup=group, showlegend=False, visible=True,
                name=frame + ' +' + axis + '箭头', hoverinfo='skip',
                meta=dict(role='reference_arrow', frame=frame, axis=axis)))
    # Include origins/axis endpoints in the initial view and preserve equal
    # coordinate spans across scenes. Do not recenter or transform any data.
    bounds = {}
    for scene in scene_frames:
        layout = fig.layout[scene]
        bounds[scene] = []
        for axis in 'xyz':
            old = getattr(layout, axis + 'axis').range
            lo, hi = old if old else (0, AXIS_LENGTH_MM)
            bounds[scene].append((min(lo, -35.0), max(hi, AXIS_LENGTH_MM + 35.0)))
    span = max(hi - lo for xyz in bounds.values() for lo, hi in xyz)
    for scene, xyz in bounds.items():
        for axis, (lo, hi) in zip('xyz', xyz):
            center = (lo + hi) / 2
            getattr(fig.layout[scene], axis + 'axis').range = [center - span/2, center + span/2]
    return fig
