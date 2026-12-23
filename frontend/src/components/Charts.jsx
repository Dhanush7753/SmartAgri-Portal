import {ResponsiveContainer,LineChart,Line,BarChart,Bar,XAxis,YAxis,CartesianGrid,Tooltip} from "recharts";
import {fmt} from "./UI";
const green="#2e7d52";
const ochre="#c18a45";
const tooltip={borderRadius:10,border:"1px solid #dce4dc",fontSize:13,boxShadow:"0 8px 24px #14291912"};
export function YieldTrend({data=[]}){
 if(!data.length)return <div className="empty-state">No historical observations for this selection.</div>;
 return <div className="chart"><ResponsiveContainer width="100%" height={260}><LineChart data={data} margin={{top:12,right:15,left:0,bottom:4}}><CartesianGrid strokeDasharray="3 4" vertical={false} stroke="#e7ece5"/><XAxis dataKey="year" tick={{fontSize:11}} tickLine={false} axisLine={false} minTickGap={16}/><YAxis tick={{fontSize:11}} tickLine={false} axisLine={false}/><Tooltip contentStyle={tooltip} formatter={v=>[fmt(Number(v),3),"Median source yield"]}/><Line type="monotone" dataKey="median_yield" stroke={green} strokeWidth={3} dot={false} activeDot={{r:5}}/></LineChart></ResponsiveContainer></div>
}
export function CoverageChart({data=[],dataKey="records",name="Records",limit=8,color=green}){
 const items=data.slice(0,limit);
 if(!items.length)return <div className="empty-state">No records for this selection.</div>
 return <div className="chart"><ResponsiveContainer width="100%" height={Math.max(230,items.length*33+20)}><BarChart data={items} layout="vertical" margin={{top:5,right:18,left:12,bottom:5}}><CartesianGrid strokeDasharray="3 4" horizontal={false} stroke="#e5ebe4"/><XAxis type="number" tick={{fontSize:11}} axisLine={false} tickLine={false}/><YAxis type="category" dataKey="label" width={114} tick={{fontSize:11}} tickLine={false} axisLine={false}/><Tooltip contentStyle={tooltip} formatter={v=>[fmt(Number(v),3),name]}/><Bar dataKey={dataKey} fill={color} radius={[0,5,5,0]} maxBarSize={21}/></BarChart></ResponsiveContainer></div>
}
export function SeasonChart({data=[]}){
 if(!data.length)return <div className="empty-state">No seasonal records.</div>
 return <div className="chart"><ResponsiveContainer width="100%" height={240}><BarChart data={data} margin={{top:10,right:10,left:0,bottom:8}}><CartesianGrid strokeDasharray="3 4" vertical={false} stroke="#e7ece5"/><XAxis dataKey="label" tick={{fontSize:11}} tickLine={false} axisLine={false}/><YAxis tick={{fontSize:11}} tickLine={false} axisLine={false}/><Tooltip contentStyle={tooltip} formatter={v=>[fmt(Number(v)),"Records"]}/><Bar dataKey="records" fill={ochre} radius={[6,6,0,0]} maxBarSize={42}/></BarChart></ResponsiveContainer></div>
}
