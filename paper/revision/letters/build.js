const fs=require('fs');
const {Document,Packer,Paragraph,TextRun,AlignmentType,BorderStyle,ShadingType}=require('docx');
const {INTRO,R1,R2,R3}=require('./content.js');
function runs(s,opt={}){const out=[];s.split(/(\[\[.*?\]\])/).forEach(t=>{if(!t)return;
 if(t.startsWith('[['))out.push(new TextRun({text:t.slice(2,-2),highlight:'cyan',...opt}));else out.push(new TextRun({text:t,...opt}));});return out;}
const P=(s,o={})=>new Paragraph({children:runs(s,o.run||{}),spacing:{after:120,line:276},...(o.p||{})});
function build(n,items,file){
 const ch=[];
 ch.push(new Paragraph({children:[new TextRun({text:`Response to Reviewer ${n}`,bold:true,size:32})],spacing:{after:120}}));
 ch.push(P('Manuscript IoT-4746968: "CERTA: Certified Fast Paths for Efficient IoT Intrusion Detection with Expert-Relative Per-Class Recall Guarantees" (revised title)',{run:{italics:true}}));
 ch.push(P('Dear Reviewer,'));
 ch.push(P(INTRO(n)));
 items.forEach((it,i)=>{
  ch.push(new Paragraph({children:[new TextRun({text:`Comment ${i+1}`,bold:true,size:24})],spacing:{before:240,after:80},keepNext:true}));
  ch.push(new Paragraph({children:runs(it.c,{italics:true,color:'404040'}),spacing:{after:120,line:276},indent:{left:360},
     border:{left:{style:BorderStyle.SINGLE,size:12,color:'A0A0A0',space:8}},keepNext:true}));
  it.r.forEach((r,j)=>ch.push(new Paragraph({children:[...(j===0?[new TextRun({text:'Response: ',bold:true})]:[]),...runs(r)],spacing:{after:120,line:276}})));
  ch.push(new Paragraph({children:[new TextRun({text:'Changes in the manuscript: ',bold:true}),...runs(it.ch)],spacing:{after:160,line:276}}));
 });
 ch.push(P('We thank the reviewer again for comments that substantially improved the paper.',{p:{spacing:{before:240,after:120}}}));
 ch.push(P('Sincerely,'));ch.push(P('The authors'));
 const doc=new Document({styles:{default:{document:{run:{font:'Palatino Linotype',size:21}}}},
  sections:[{properties:{page:{size:{width:11906,height:16838},margin:{top:1134,bottom:1134,left:1134,right:1134}}},children:ch}]});
 return Packer.toBuffer(doc).then(b=>fs.writeFileSync(file,b));
}
Promise.all([build(1,R1,'Response_to_Reviewer_1.docx'),build(2,R2,'Response_to_Reviewer_2.docx'),build(3,R3,'Response_to_Reviewer_3.docx')]).then(()=>console.log('ok'));
