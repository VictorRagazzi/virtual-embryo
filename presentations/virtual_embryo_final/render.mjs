const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
import fs from 'node:fs';
import path from 'node:path';
const slides=10;
const dir=path.dirname(new URL(import.meta.url).pathname);
const browser=await chromium.launch({headless:true,args:['--no-sandbox'],...(process.env.CHROME_PATH?{executablePath:process.env.CHROME_PATH}:{})});
const page=await browser.newPage({viewport:{width:1280,height:720},deviceScaleFactor:1});
await page.goto('file://'+dir+'/apresentacao.html');await page.evaluate(()=>document.fonts.ready);
const reports=[];
for(let i=0;i<slides;i++){
 await page.evaluate(i=>show(i),i);
 await page.screenshot({path:dir+`/preview/slide-${String(i+1).padStart(2,'0')}.png`});
 reports.push(await page.evaluate(()=>{const s=document.querySelector('.slide.active');const f=s.querySelector('footer').getBoundingClientRect();let issues=[];for(const e of s.querySelectorAll('.content p,.content article,.content table,.content .callout,.content .flow,.content svg')){const r=e.getBoundingClientRect();if(r.bottom>f.top-5||r.left<40||r.right>1240)issues.push({tag:e.tagName,text:e.textContent.slice(0,90),bottom:r.bottom,footer:f.top});}return {slide:index+1,issues}}));
}
await page.keyboard.press('Home');await page.keyboard.press('ArrowRight');const navigation=await page.evaluate(()=>index===1);await page.keyboard.press('End');const end=await page.evaluate(()=>index===slides.length-1);
await page.emulateMedia({media:'print'});await page.pdf({path:dir+'/apresentacao.pdf',preferCSSPageSize:true,printBackground:true,displayHeaderFooter:false});
for(let i=0;i<slides;i++)await page.screenshot({path:dir+`/preview/print-${String(i+1).padStart(2,'0')}.png`,fullPage:true,clip:{x:0,y:720*i,width:1280,height:720}});
fs.writeFileSync(dir+'/validation.json',JSON.stringify({slides,navigation:navigation&&end,layout:reports},null,2));await browser.close();console.log(JSON.stringify({navigation:navigation&&end,layout:reports}));
