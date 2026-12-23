import {LandPlot,MapPin,Sprout,Database,Wheat,ArrowUpRight,Leaf,ChartNoAxesCombined,SlidersHorizontal} from "lucide-react";
import {Link} from "react-router-dom";
import {api} from "../services/api";
import {useData} from "../services/useData";
import {PageHeading,Stat,Panel,State,ActionLink,fmt} from "../components/UI";
import {YieldTrend,SeasonChart} from "../components/Charts";
import paddy from "../assets/paddy-field.jpg";

export default function Dashboard(){
 const query=useData(signal=>Promise.all([api.analytics({},signal),api.performance(signal)]).then(([data,performance])=>({data,performance})),[]);
 const a=query.data?.data,p=query.data?.performance?.models||[];
 const rec=p.find(m=>m.task==="recommendation"),yieldModel=p.find(m=>m.task==="yield_general");
 return <>
  <PageHeading title="Agricultural dashboard" description="Explore crop data and make informed planting decisions."/>
  <section className="hero"><div className="hero-copy"><div className="hero-kicker"><Sprout size={15}/> SMART FARMING</div><h2>Better decisions.<br/>Healthier harvests.</h2><p>Estimate crop yield, discover suitable crops and understand historical agricultural conditions using trained machine learning models.</p><ActionLink to="/yield">Predict crop yield</ActionLink><Link to="/recommendation" className="hero-text-link">Explore crop suitability <ArrowUpRight size={15}/></Link></div><div className="hero-photo" style={{backgroundImage:`url(${paddy})`}} role="img" aria-label="Farmers working in green paddy fields in Karnataka"><span>Karnataka, India</span></div></section>
  <div className="section-head"><h2>Dataset overview</h2><span>{a?`${a.year_min}–${a.year_max} historical data`:"Historical dataset"}</span></div>
  {query.loading||query.error?<State loading={query.loading} error={query.error} onRetry={query.retry}/>:a&&<>
   <div className="stats-grid">
    <Stat icon={Database} label="Yield observations" value={fmt(a.total_yield_records)} detail="Historical records"/>
    <Stat icon={Wheat} label="Crop categories" value={fmt(a.unique_crops)} detail="In yield dataset"/>
    <Stat icon={MapPin} label="Regions covered" value={fmt(a.unique_locations)} detail="States and territories"/>
    <Stat icon={Leaf} label="Soil & climate samples" value={fmt(a.total_recommendation_records)} detail="Recommendation dataset"/>
   </div>
   <div className="two-column">
    <Panel title={`${a.crop} yield over time`} subtitle="Median historical yield · source units" extra={<Link to="/analytics" className="quiet-link">View analytics <ArrowUpRight size={14}/></Link>}><YieldTrend data={a.trends}/></Panel>
    <Panel title="Seasonal coverage" subtitle="Number of dataset observations"><SeasonChart data={a.season_coverage}/></Panel>
   </div>
   <div className="section-head"><h2>Trained model performance</h2><Link to="/analytics" className="quiet-link">Compare models <ArrowUpRight size={14}/></Link></div>
   <div className="two-column model-overview">
    {yieldModel&&<Panel><div className="model-stat"><span className="stat-icon"><Wheat size={21}/></span><div><small>GENERAL CROP YIELD</small><h3>{yieldModel.selected_model}</h3><p>Held-out test R² (source-scale)</p></div><strong>{fmt(yieldModel.test_metrics.r2_raw,3)}</strong></div></Panel>}
    {rec&&<Panel><div className="model-stat"><span className="stat-icon"><Leaf size={21}/></span><div><small>CROP RECOMMENDATION</small><h3>{rec.selected_model}</h3><p>Held-out classification accuracy</p></div><strong>{fmt(rec.test_metrics.accuracy*100,1)}%</strong></div></Panel>}
   </div>
   </>}
   <div className="section-head"><h2>Decision tools</h2></div>
   <div className="tools-grid">
    {[[Wheat,"Crop yield prediction","Estimate yield from crop, region, season, rainfall and area.","/yield"],[SlidersHorizontal,"Crop recommendation","Compare crops based on soil and environmental conditions.","/recommendation"],[ChartNoAxesCombined,"Agricultural analytics","Explore year, state and seasonal trends.","/analytics"]].map(([Icon,title,description,to])=><Link key={to} className="tool-card" to={to}><span className="stat-icon"><Icon size={22}/></span><h3>{title}</h3><p>{description}</p><span className="tool-arrow">Open tool <ArrowUpRight size={14}/></span></Link>)}
   </div>
 </>
}
