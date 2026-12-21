"use strict";
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");

const VOCAB_SIZE = 1024;
const EOS_TOKEN = "\\uE000";
const STABLE_VOCABULARY_VERSION = "v0.18.6";
const STABLE_VOCABULARY = [":",",",".","0","1","2","sherlock","user","4","3","5","6","8","7","9","the","?","what","is","are","to","a","in","how","many","of","by","sequence","and","number","these","order","alphabet","letters","percent","this","next","convert","into","pencils","find","books","follow","instruction","plus","use","stickers","marbles","metres","has","each","i","numbers","there","remain","continue","%","centimetres","shop","x","t","altogether","v","b","r","y","out","c","l","o","s","f","e","g","h","p","j","u","d","q","z","w","m","n","you","calculate","put","finding","complete","equal","term","k","multiplied","kilometres","write","work","bag","boxes","it","cards","alphabetical","letter","equally","box","sells","at","more","following","grams","value","millimetres","arrange","sort","does","divide","kilograms","minus","when","added","comes","minutes","shared","using","with","look","ascending","descending","group","change","bags","after","get","total","which","result","can","between","(",")","packs","places","groups","hours","on","have","new","do","then","receives","them","full","teacher","amount","contains","word","away","seconds","one","from","library","child","children","words","world","sentence","that","\"","add","an","decrease","falls","increase","its","largest","left","percentage","position","puts","reduced","shelves","smallest","sum","taken","used","me","help","for","holds","go","sold","we","about","before","litres","millilitres","!","now","answer","another","had","lent","clear","days","was","reduce","starting","river","th","across","adds","among","borrowed","difference","discount","division","explored","idea","if","move","multiply","price","product","pupil","pupils","reach","read","receive","remaining","remains","removed","represents","reverse","rises","rows","shares","their","topic","visited","wide","given","gives","question","am","day","-","explain","your","good","hello","hi","needed","or","task","try","strawberry","something","hey","tell","watermelon","need","papaya","rocket","want","bird","fox","inventor","robot","back","ideas","tomato","make","pencil","planet","problem","cloud","today","fig","give","grape","melon","bridge","through","time","blue","kiwi","plum","us","apricot","explanation","milligrams","explore","forest","forward","orange","small","castle","interesting","pear","lemon","date","garden","start","stone","let","project","step","yellow","apple","green","ready","school","example","useful","will","part","questions","banana","silver","berry","could","like","peach","quince","raspberry","take","would","understand","build","cherry","simple","window","choose","st","mango","thunder","solve","learning","nd","puzzle","rd","whenever","difficult","not","see","show","test","curious","first","main","practice","smaller","steps","clever","enormous","bright","ask","practise","some","together","later","science","again","break","goodbye","learn","problems","share","should","clearer","fine","method","return","short","so","welcome","working","ancient","brave","careful","cheerful","colourful","friendly","gentle","glowing","mysterious","patient","peaceful","powerful","quiet","sleepy","swift","tiny","talk","conversation","mind","send","feel","think","all","begin","bye","come","confusing","feels","great","helped","made","my","stuck","studying","sure","things","where","why","afternoon","answers","approach","asking","be","become","carefully","check","checking","connect","course","describing","details","different","easier","evening","everything","examples","few","goal","hiya","important","keep","key","little","may","mistakes","morning","needs","parts","pause","progress","reasoning","remember","review","same","separate","simpler","still","subject","tool","unclear","were","yes","challenge","discover","hear","here","interested","nice","shall","skill","solving","started","tricky","abilities","better","cannot","circle","country","creative","designed","detail","experiment","fact","finished","frustrated","happen","having","inspiration","know","lost","makes","market","mean","mistake","motivation","overwhelmed","picture","plan","please","revise","sense","spider","study","teach","thank","thanks","way","worried","yet","zipper","absolutely","action","adapt","although","appear","around","basic","basics","because","begins","best","biology","but","calculator","camera","care","causing","changes","checked","choosing","clarify","clearly","closely","compare","confidence","connections","create","curiosity","decide","did","discoveries","distant","down","easiest","encourages","energy","engineering","enjoy","especially","every","everyday","evidence","examine","experimental","explaining","explanations","exploring","familiar","family","far","fascinating","finish","focusing","followed","frustrating","galaxies","giving","glad","goes","guitar","happy","hope","identify","immediately","include","incomplete","incorrect","information","interactive","interests","investigate","investigation","island","jacket","known","language","larger","lead","lesson","level","manageable","mathematics","model","moment","most","nature","normal","notes","notice","objects","ocean","often","once","ordinary","other","own","pace","patterns","physics","pieces","point","points","possible","prototype","quiz","rather","reasonable","rely","request","rest","right","seems","several","shape","shells","shorter","similar","skills","solution","solves","sounds","space","splitting","station","stays","steady","structured","summaries","summer","supporting","surprising","systems","tackle","tasks","technology","telling","than","topics","tried","trouble","two","understanding","up","version","well","whole","worked","workload","works","worth","yourself","beach","candle","dragon","music","purple","rabbit","shadow","travel","tunnel","valley","dinner","hammer","kitten","ladder","mirror","monkey","mountain","people","pocket","rainbow","village","winter","carpet","colour","computer","friend","ticket"];

function normaliseToken(token) {
  if (token[0] === "\\n") return "\\n\\n";
  if (token[0] === " " || token[0] === "\\t") return " ";
  return token;
}
function walkTokens(text, callback) {
  const pattern = /[a-z]+(?:'[a-z]+)?|[0-9]|[ \\t]+|\\n+|[^a-z0-9\\s]/g;
  let match;
  while ((match = pattern.exec(text)) !== null) callback(normaliseToken(match[0]));
}
function markAssistantEndTokens(text) {
  const rolePattern = /(?:^|\\n)(user|sherlock):[ \\t]*/g;
  let output = "", cursor = 0, activeRole = null, match;
  while ((match = rolePattern.exec(text)) !== null) {
    output += text.slice(cursor, match.index);
    if (activeRole === "sherlock") output += EOS_TOKEN;
    output += match[0];
    cursor = rolePattern.lastIndex;
    activeRole = match[1];
  }
  output += text.slice(cursor);
  if (activeRole === "sherlock") output += EOS_TOKEN;
  return output;
}
function sha256(value) {
  return crypto.createHash("sha256").update(value).digest("hex");
}
function buildTokenizer(datasetRoot) {
  const root = path.resolve(datasetRoot);
  if (!fs.existsSync(root)) throw new Error("V3 dataset directory does not exist: " + root);
  const categories = fs.readdirSync(root, {withFileTypes:true})
    .filter(entry=>entry.isDirectory()).map(entry=>entry.name).sort();
  const files = [];
  for (const category of categories) {
    const directory = path.join(root, category);
    const shards = fs.readdirSync(directory).filter(name=>/^train-\\d{4}\\.txt$/.test(name)).sort();
    if (!shards.length) throw new Error("Category has no training shards: " + category);
    for (const name of shards) files.push(path.join(directory, name));
  }
  if (!files.length) throw new Error("No V3 training shards were found.");
  const counts = new Map();
  const sourceHashes = [];
  for (const file of files) {
    const raw = fs.readFileSync(file);
    sourceHashes.push({path:path.relative(root,file).split(path.sep).join("/"),sha256:sha256(raw)});
    const text = markAssistantEndTokens(raw.toString("utf8").toLowerCase());
    walkTokens(text, token=>counts.set(token,(counts.get(token)||0)+1));
  }
  const vocabulary = new Array(VOCAB_SIZE).fill(null);
  const tokenToId = new Map();
  const add = token => {
    if (tokenToId.has(token) || vocabulary.length <= tokenToId.size) return;
    const id = tokenToId.size;
    tokenToId.set(token,id);
    vocabulary[id]=token;
  };
  add("<unk>"); add(" "); add("\\n\\n"); add(EOS_TOKEN);
  for (const token of STABLE_VOCABULARY) add(token);
  for (const token of ["'", ";"]) add(token);
  const ranked = Array.from(counts.entries())
    .filter(([token])=>token!==" "&&token!=="\\n\\n"&&token!==EOS_TOKEN)
    .sort((a,b)=>b[1]-a[1]||(a[0]<b[0]?-1:a[0]>b[0]?1:0));
  for (const [token] of ranked) add(token);
  const canonical = JSON.stringify({vocabulary,vocabularySize:tokenToId.size,stableVocabularyVersion:STABLE_VOCABULARY_VERSION});
  return {
    schema:"sherlock-v3-shared-tokenizer",schemaVersion:1,
    vocabularySize:tokenToId.size,vocabCapacity:VOCAB_SIZE,
    stableVocabularyVersion:STABLE_VOCABULARY_VERSION,
    tokenizationPattern:"[a-z]+(?:'[a-z]+)?|[0-9]|[ \\t]+|\\n+|[^a-z0-9\\s]",
    vocabulary,sourceHashes,
    corpusManifestSha256:sha256(JSON.stringify(sourceHashes)),
    tokenizerFingerprint:sha256(canonical)
  };
}
function main() {
  const args=process.argv.slice(2);
  const rootArg=args.find(x=>x.startsWith("--dataset-root="));
  const outArg=args.find(x=>x.startsWith("--output="));
  const root=rootArg?rootArg.slice("--dataset-root=".length):path.join(__dirname,"../../data/public-v3");
  const output=outArg?outArg.slice("--output=".length):path.join(root,"tokenizer.json");
  const tokenizer=buildTokenizer(root);
  fs.writeFileSync(output,JSON.stringify(tokenizer,null,2)+"\\n");
  process.stdout.write(JSON.stringify({event:"v3-tokenizer-built",vocabularySize:tokenizer.vocabularySize,
    tokenizerFingerprint:tokenizer.tokenizerFingerprint,categories:tokenizer.sourceHashes.length})+"\\n");
}
if(require.main===module) main();
module.exports={buildTokenizer,walkTokens,markAssistantEndTokens,STABLE_VOCABULARY};
