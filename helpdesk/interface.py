"""Presentation helpers for the OVIT student desk."""


import streamlit as st


def campus():
    """A fictional campus drawn in elevation, with an open arcade and clock tower."""
    def arcade(x, n):
        return ''.join(f'<path d="M{i} 102V83a6 6 0 0 1 12 0v19M{i+2} 63h8v8h-8zM{i+6} 63v8"/>' for i in range(x,x+16*n,16))

    def tree(x, y, scale):
        return f"""<g transform="translate({x} {y}) scale({scale})">
        <path fill="none" d="M0 33C-14 34-16 22-11 16C-15 9-6 7-6 3C-4-5 6-5 8 5Q16 9 12 17C21 28 9 35 0 33Z"/>
        <path d="M0 45V12m0 16 7-8m-7 2-5-6m0 14q-7-3-5-10"/></g>"""

    trees = ''.join(tree(*v) for v in [(52,71,.7),(70,46,1.25),(87,66,.8),(116,80,.5),(285,78,.55),(317,56,1),(338,41,1.36),(359,71,.7)])
    drawing = f"""<svg xmlns="http://www.w3.org/2000/svg" aria-hidden="true" viewBox="0 0 410 118" fill="none" stroke="#42836e" stroke-width="1.35" stroke-linejoin="round" stroke-linecap="round">
    <circle cx="259" cy="39" r="25" fill="#e6ad54" stroke="none" opacity=".78"/>
    <path d="M104 36q5-2 9 3 2-6 9-7m10-10q4 0 6 3 3-5 7-4m156 17q5-1 8 3 3-5 8-4"/>
    <path fill="none" d="M84 102V58l14-13h85m44 0h85l14 13v44"/>
    <path d="M82 58h95m56 0h95M84 61h86m70 0h86M84 74h81m80 0h81M98 48h85m44 0h85"/>
    {arcade(90,5)}{arcade(244,5)}
    <path fill="none" d="M183 59V35h4V24h-3l21-15 21 15h-3v11h4v24z"/>
    <circle cx="205" cy="36" r="8"/><path d="M205 30v6l4 2m-22-14h36m-32 2v20m28-20v20M205 9V2"/>
    <path fill="none" d="M165 102V66h-5l45-23 45 23h-5v36z"/>
    <path d="M165 66h80m-75-3 35-16 35 16zM165 70h80m-76 2v27h6V72m9 0v27h6V72m30 0v27h6V72m9 0v27h6V72m-45 28V84a9 9 0 0 1 18 0v16m-9-24v23m-41 0h82m-86 6h90m-95 3h100"/>
    {trees}<path d="M29 102h352M67 106h49m164 0h63M11 102h11m366 0h11M184 111l-11 5m53-5 11 5"/>
    </svg>"""
    return drawing


def dashboard(metrics):
    m = metrics
    st.header("Evaluation")
    st.caption(f"{m['total_queries']} test queries · {m['supported_queries']} supported · {m['unsupported_queries']} unsupported")
    fields = [("Overall accuracy","overall_accuracy"),("Top 1","top1_supported_accuracy"),
              ("Top 3","top3_supported_accuracy"),("Unsupported detection","unsupported_detection_rate")]
    with st.container(key="numbers",horizontal=True):
        for name,key in fields:
            st.metric(name,f"{m[key]:.2%}")
    choice = st.segmented_control("Compare", ["Question type","Category"], default="Question type",required=True)
    by_type = choice == "Question type"
    rows = m["per_query_type" if by_type else "per_category"]
    title = "Accuracy" if by_type else "Top-1 retrieval"
    count = sum(r["count"] for r in rows.values())
    labels = [k.replace("out_of_scope","Unsupported").replace("ambiguous","Ambiguous").replace("direct","Direct").replace("paraphrase","Paraphrase") for k in rows]
    values = [round(v["accuracy" if by_type else "top1_accuracy"]*100,2) for v in rows.values()]
    st.subheader(f"{title} by {choice.lower()}")
    st.caption(f"{m['total_queries']} test queries" if by_type else f"{count} supported queries with a category label")
    st.echarts_chart({
        "tooltip":{"trigger":"axis","axisPointer":{"type":"shadow"}},
        "grid":{"containLabel":False,"left":116,"right":60,"top":8,"bottom":28},
        "xAxis":{"max":100,"type":"value","interval":50,"axisLabel":{"formatter":"{value}%"}},
        "yAxis":{"type":"category","inverse":True,"data":labels},
        "series":[{"name":title+" (%)","type":"bar","barWidth":16,"data":values,
                   "itemStyle":{"color":"#369577","borderRadius":[0,4,4,0]},
                   "label":{"show":True,"position":"right","formatter":"{c}%"}}],
    },height=48*len(labels)+44,alt=" · ".join(f"{k} {v}%" for k,v in zip(labels,values)))
    st.caption(f"Category accuracy {m['category_accuracy']:.2%} · False acceptance {m['false_acceptance_rate']:.2%} · Incorrect rejection {m['incorrect_rejection_rate']:.2%} · Mean response {m['average_response_time_ms']} ms")
    st.caption(f"{m['config_name']} · Threshold {m['threshold']:.2f} · Evaluated {m['evaluated_at_utc'][:10]}")
