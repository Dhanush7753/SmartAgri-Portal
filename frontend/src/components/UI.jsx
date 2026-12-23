import {AlertCircle,ArrowRight,Info,LoaderCircle,RefreshCw} from "lucide-react";
import {Link} from "react-router-dom";
export const fmt=(n,d=0)=>typeof n==="number"&&Number.isFinite(n)?n.toLocaleString("en-IN",{maximumFractionDigits:d,minimumFractionDigits:0}):"—";
export const nice=(s="")=>s.replaceAll("_"," ").replace(/\b\w/g,x=>x.toUpperCase());
export function PageHeading({title,description,action}){return <div className="page-heading"><div><h1>{title}</h1><p>{description}</p></div>{action}</div>}
export function Panel({title,subtitle,children,extra,className=""}){return <section className={"panel "+className}>{(title||extra)&&<div className="panel-head"><div>{title&&<h2>{title}</h2>}{subtitle&&<p>{subtitle}</p>}</div>{extra}</div>}{children}</section>}
export function State({loading,error,onRetry,empty}){
 if(loading)return <div className="loading-state" role="status"><LoaderCircle className="spin" size={22}/> Loading data…</div>;
 if(error)return <div className="error-state" role="alert"><AlertCircle size={21}/><div><strong>Unable to load data</strong><p>{error}</p>{onRetry&&<button className="button secondary small" onClick={onRetry}><RefreshCw size={15}/> Retry</button>}</div></div>;
 if(empty)return <div className="empty-state">{empty}</div>;
 return null;
}
export function Notice({children,type="info"}){const Icon=type==="warning"?AlertCircle:Info;return <div className={"notice "+type}><Icon size={18}/><div>{children}</div></div>}
export function WarningList({warnings=[]}){return warnings.length?<div className="warnings" role="status"><AlertCircle size={20}/><div><strong>Interpret with care</strong><ul>{warnings.map((w,i)=><li key={i}>{w}</li>)}</ul></div></div>:null}
export function Stat({icon:Icon,label,value,detail}){return <div className="stat"><span className="stat-icon"><Icon size={20}/></span><div><p>{label}</p><strong>{value}</strong>{detail&&<small>{detail}</small>}</div></div>}
export function ActionLink({to,children,secondary=false}){return <Link className={"button "+(secondary?"secondary":"primary")} to={to}>{children}<ArrowRight size={17}/></Link>}
export function Field({label,help,children}){return <label className="field"><span>{label}</span>{children}{help&&<small>{help}</small>}</label>}
