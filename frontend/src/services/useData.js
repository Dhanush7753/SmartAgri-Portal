import {useEffect,useState} from "react";
import {errorText} from "./api";
export function useData(load,dependencies=[]){
  const [state,setState]=useState({data:null,loading:true,error:""});
  const [retry,setRetry]=useState(0);
  useEffect(()=>{
    const controller=new AbortController();
    setState(prev=>({...prev,loading:true,error:""}));
    Promise.resolve().then(()=>load(controller.signal)).then(data=>{
      if(!controller.signal.aborted)setState({data,loading:false,error:""});
    }).catch(err=>{
      if(!controller.signal.aborted)setState(prev=>({...prev,loading:false,error:errorText(err)}));
    });
    return ()=>controller.abort();
  },[...dependencies,retry]);
  return {...state,retry:()=>setRetry(v=>v+1)};
}
