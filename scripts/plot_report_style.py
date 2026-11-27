"""Shared readable legends for paired across-run and within-run statistics."""
COLORS={'raw':'#9467bd','standing':'#17becf'}
STATION_COLORS=('#d62728', '#2ca02c', '#e69f00', '#1f77b4', '#3366aa', '#b64d7e')

def keypoint_std_legends(fig):
    """One explicit legend per subplot, identical frame colors and distinct world styles."""
    stations=list(dict.fromkeys(trace.name for trace in fig.data if trace.name not in COLORS))
    colors=COLORS | {name: STATION_COLORS[i % len(STATION_COLORS)] for i, name in enumerate(stations)}
    for trace in fig.data:
        frame=trace.name
        trace.line.color=colors.get(frame,'#555555')
        trace.marker.color=colors.get(frame,'#555555')
        trace.line.dash='dot' if frame=='raw' else 'dash' if frame=='standing' else 'solid'
        trace.marker.symbol='square' if frame=='raw' else 'diamond' if frame=='standing' else 'circle'
        trace.line.width=2
        trace.showlegend=True
        trace.legend='legend2' if trace.yaxis=='y2' else 'legend'
    lower=fig.layout.yaxis2.domain[1] if fig.layout.yaxis2.domain else .425
    fig.update_layout(legend=dict(x=1.01,y=1,yanchor='top',title=dict(text='上图：参考坐标系'),groupclick='togglegroup'),legend2=dict(x=1.01,y=lower,yanchor='top',title=dict(text='下图：参考坐标系'),groupclick='togglegroup'),margin=dict(r=250,t=100,b=70),height=1000)
    return fig
