import {useState} from "react";
import {ChartNoAxesCombined,Filter} from "lucide-react";
import {api} from "../services/api";
import {useData} from "../services/useData";
import {PageHeading,Panel,Field,State,Notice,fmt,nice} from "../components/UI";
import {YieldTrend,CoverageChart,SeasonChart} from "../components/Charts";
function ScoreTable({model}){
 const rec=model.task==="recommendation", metric=rec?"accuracy":"r2_raw";
 const rows=Object.entries(model.test_all_models||{});
 return <div className="table-wrap"><table><thead><tr><th>Model</th><th>{rec?"Test accuracy":"Test R²"}</th><th>{rec?"Macro F1":"Test MAE (raw)"}</th><th>{rec?"Top 3 accuracy":"Normalized MAE"}</th></tr></thead><tbody>{rows.map(([name,m])=><tr key={name} className={name===model.selected_model?"selected-row":""}><td>{name}{name===model.selected_model&&<small className="selected-mark">Selected</small>}</td><td>{rec?`${fmt(m[metric]*100,2)}%`:fmt(m[metric],4)}</td><td>{fmt(rec?m.f1_macro:m.mae_raw,4)}</td><td>{rec?`${fmt(m.top3_accuracy*100,2)}%`:fmt(m.macro_normalized_mae,4)}</td></tr>)}</tbody></table></div>
}
export default function Analytics(){
 const [filters,set]=useState({crop:"Rice",state:"",season:""});
 const options=useData(s=>Promise.all([api.crops(s),api.locations({},s)]).then(([c,l])=>({c,l})),[]);
 const data=useData(s=>api.analytics(Object.fromEntries(Object.entries(filters).filter(([,v])=>v)),s),[filters.crop,filters.state,filters.season]);
 const perf=useData(s=>api.performance(s),[]);
 const a=data.data;
 return <><PageHeading title="Agricultural analytics" description="Inspect historical crop data and compare genuinely measured model performance."/>
 <Panel><div className="filter-bar"><span className="filter-label"><Filter size={17}/> Data filters</span><Field label="Crop"><select value={filters.crop} onChange={e=>set(f=>({...f,crop:e.target.value}))}>{(options.data?.c.historical_crops||["Rice"]).map(c=><option key={c}>{c}</option>)}</select></Field><Field label="State / territory"><select value={filters.state} onChange={e=>set(f=>({...f,state:e.target.value}))}><option value="">All states</option>{options.data?.l.states.map(c=><option key={c}>{c}</option>)}</select></Field><Field label="Season"><select value={filters.season} onChange={e=>set(f=>({...f,season:e.target.value}))}><option value="">All seasons</option>{options.data?.l.seasons.map(c=><option key={c}>{c}</option>)}</select></Field><button className="button secondary" onClick={()=>set({crop:"Rice",state:"",season:""})}>Reset</button></div>{options.error&&<State error={options.error} onRetry={options.retry}/>}</Panel>
 {data.loading||data.error?<State loading={data.loading} error={data.error} onRetry={data.retry}/>:a&&<>
 <Panel title={`${a.crop} · historical yield`} subtitle={`${fmt(a.filtered_records)} matching observations · recorded source units`}><YieldTrend data={a.trends}/></Panel>
 <div className="two-column"><Panel title="Regional crop yield" subtitle={`Median recorded ${a.crop} yield by state`}><CoverageChart data={a.regions} dataKey="median_yield" name="Median source yield"/></Panel><Panel title="Seasonal crop yield" subtitle={`Median recorded ${a.crop} yield by season`}><CoverageChart data={a.seasons} dataKey="median_yield" color="#c18a45" name="Median source yield"/></Panel></div>
 <div className="two-column"><Panel title="Crop representation" subtitle="Most represented crops · dataset record counts"><CoverageChart data={a.crops}/></Panel><Panel title="Production by region" subtitle={`Median recorded production for ${a.crop}; source units`}><CoverageChart data={a.regions} dataKey="median_production" name="Median production"/></Panel></div>
 <Notice>{a.warnings.join(" ")}</Notice>
 </>}
 <div className="section-head"><h2>Model performance</h2><ChartNoAxesCombined size={21}/></div>
 {perf.loading||perf.error?<State loading={perf.loading} error={perf.error} onRetry={perf.retry}/>:perf.data&&<>{perf.data.models.map(model=><Panel key={model.task} title={nice(model.task)} subtitle={`Selected by ${nice(model.validation_selection_metric)} on validation · ${model.selected_model}`}><ScoreTable model={model}/><p className="muted table-note">{model.limits}</p></Panel>)}<Notice>{perf.data.note}</Notice></>}
 </>
}
