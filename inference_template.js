/* CNN 推理引擎（纯 JS，与 Python 训练端结构完全一致）
 * 依赖 window.CNN_MODEL 权重对象
 */
window.CNN = (function(){
function relu(x){return x>0?x:0}

// 卷积：输入 Nx3x48x48（展平数组），输出通道数8/16
function conv(x, C, H, W, w, b, CO, k){
 var oh=H-k+1, ow=W-k+1, out=new Float32Array(CO*oh*ow);
 for(var c=0;c<CO;c++)for(var i=0;i<oh;i++)for(var j=0;j<ow;j++){
  var s=b[c];
  for(var ch=0;ch<C;ch++)for(var ki=0;ki<k;ki++)for(var kj=0;kj<k;kj++){
   s+=w[((c*C+ch)*k+ki)*k+kj]*x[(ch*H+i+ki)*W+j+kj];
  }
  out[c*oh*ow+i*ow+j]=relu(s);
 }
 return {data:out,C:CO,H:oh,W:ow};
}
function pool(x,s){
 var oh=Math.floor(x.H/s),ow=Math.floor(x.W/s),out=new Float32Array(x.C*oh*ow);
 for(var c=0;c<x.C;c++)for(var i=0;i<oh;i++)for(var j=0;j<ow;j++){
  var m=-1e9;
  for(var a=0;a<s;a++)for(var b=0;b<s;b++){
   var v=x.data[(c*x.H+i*s+a)*x.W+j*s+b];if(v>m)m=v;
  }
  out[c*oh*ow+i*ow+j]=m;
 }
 return {data:out,C:x.C,H:oh,W:ow};
}
function fc(x,w,b,nin,nout){
 var out=new Float32Array(nout);
 for(var o=0;o<nout;o++){var s=b[o];for(var i=0;i<nin;i++)s+=w[o*nin+i]*x[i];out[o]=relu(s)}
 return out;
}
function fcLast(x,w,b,nin,nout){
 var out=new Float32Array(nout),mx=-1e9;
 for(var o=0;o<nout;o++){var s=b[o];for(var i=0;i<nin;i++)s+=w[o*nin+i]*x[i];out[o]=s;if(s>mx)mx=s}
 var sum=0;for(var o=0;o<nout;o++){out[o]=Math.exp(out[o]-mx);sum+=out[o]}
 for(var o=0;o<nout;o++)out[o]/=sum;
 return out;
}

// 主推理：输入 48x48 的 RGB 像素 Float32Array [0,1]，归一化到 [-1,1]
function predict(pixels){
 var M=window.CNN_MODEL,SZ=48;
 // HWC -> CHW 且归一化
 var x=new Float32Array(3*SZ*SZ);
 for(var c=0;c<3;c++)for(var i=0;i<SZ;i++)for(var j=0;j<SZ;j++){
  x[(c*SZ+i)*SZ+j]=(pixels[(i*SZ+j)*3+c]-0.5)/0.5;
 }
 var o=conv(x,3,SZ,SZ,M.c1w,M.c1b,8,3);
 o=pool(o,2);
 o=conv(o.data,o.C,o.H,o.W,M.c2w,M.c2b,16,3);
 o=pool(o,2);
 var flat=o.data;
 var h=fc(flat,M.f1w,M.f1b,16*10*10,64);
 var p=fcLast(h,M.f2w,M.f2b,64,8);
 var arr=[];for(var i=0;i<8;i++)arr.push({cn:M.cn[i],en:M.classes[i],p:p[i]});
 arr.sort(function(a,b){return b.p-a.p});
 return arr;
}
return {predict:predict};
})();
