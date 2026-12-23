import {useState} from "react";
import {NavLink,Link,Outlet,useLocation} from "react-router-dom";
import {Sprout,LayoutDashboard,Wheat,Leaf,ChartNoAxesCombined,BookOpen,Menu,X,Server,ExternalLink} from "lucide-react";
import {api} from "../services/api";
import {useData} from "../services/useData";
const navigation=[["/","Dashboard",LayoutDashboard],["/yield","Yield prediction",Wheat],["/recommendation","Crop recommendation",Leaf],["/analytics","Analytics",ChartNoAxesCombined],["/about","About & methodology",BookOpen]];
export default function Layout(){
 const [mobile,setMobile]=useState(false),location=useLocation();
 const health=useData(signal=>api.health(signal),[]);
 const label=navigation.find(([p])=>p===location.pathname)?.[1]||"SmartAgri";
 const ready=health.data?.inference_ready&&!health.error;
 return <div className="app-shell">
   {mobile&&<div className="backdrop" onClick={()=>setMobile(false)}/>}
   <aside className={"sidebar "+(mobile?"open":"")}>
      <Link className="brand" to="/" onClick={()=>setMobile(false)}><span className="brand-mark"><Sprout size={27} strokeWidth={2.2}/></span><div><strong>SmartAgri<span>.</span></strong><small>AGRICULTURE PORTAL</small></div></Link>
      <button aria-label="Close menu" className="mobile-close" onClick={()=>setMobile(false)}><X size={23}/></button>
      <nav aria-label="Primary navigation"><div className="nav-label">WORKSPACE</div>
       {navigation.map(([path,title,Icon])=><NavLink key={path} to={path} end={path==="/"} className={({isActive})=>"nav-item "+(isActive?"active":"")} onClick={()=>setMobile(false)}><Icon size={20}/>{title}</NavLink>)}
      </nav>
      <div className="side-bottom"><div className="side-caption"><Server size={17}/><span>Local ML inference</span></div><div className="local-note">Predictions use your trained models.</div><a className="api-link" href={(import.meta.env.VITE_API_BASE_URL||"http://127.0.0.1:8000")+"/docs"} target="_blank" rel="noreferrer">API documentation <ExternalLink size={13}/></a></div>
   </aside>
   <div className="workspace"><header className="topbar"><div className="breadcrumb"><button className="mobile-menu" aria-label="Open menu" onClick={()=>setMobile(true)}><Menu size={25}/></button><span>Workspace</span><b>/</b><strong>{label}</strong></div><button type="button" onClick={health.retry} title="Refresh backend status" className={"connection "+(ready?"online":health.loading?"":"offline")}><span className="connection-dot"/>{health.loading?"Checking API…":ready?"Models connected":"API unavailable"}</button></header><main className="content"><Outlet context={{health}}/></main><footer className="footer">SmartAgri Portal · Agricultural decision support · Local inference</footer></div>
 </div>
}
