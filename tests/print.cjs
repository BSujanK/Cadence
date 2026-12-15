const {chromium}=require('playwright')
;(async()=>{
 const b=await chromium.launch({channel:'chrome',headless:true})
 try{
 const p=await b.newPage();await p.goto('http://127.0.0.1:8937/research')
 await p.waitForSelector('main h1')
 const f='<div style="font:10px Arial;display:flex;justify-content:space-between;width:82%;margin:auto;color:#6b5266;letter-spacing:1px"><b>CADENCE &nbsp; / &nbsp; RESEARCH &amp; METHODS</b><span class="pageNumber"></span></div>'
 await p.pdf({path:'Cadence-research.pdf',printBackground:true,format:'A4',displayHeaderFooter:true,headerTemplate:'<span></span>',footerTemplate:f,margin:{top:'16mm',bottom:'20mm',left:'18mm',right:'18mm'}})
 for(let w of [1280,375]){await p.setViewportSize({width:w,height:850});await p.screenshot({path:'work/reading'+w+'.jpg'});console.log(w,await p.evaluate(()=>[document.body.scrollWidth,document.links.length]))}
 }finally{await b.close()}
})()