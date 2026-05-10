# GoodMind

鍩轰簬 LangGraph 鐨勯€氱敤澶氭ā鍨嬬爺绌剁绾裤€傞€氳繃 meta-planner 鍔ㄦ€佽鍒掔爺绌惰瑙掞紝鏍囩绯荤粺鑷姩鍖归厤鏈€浣虫ā鍨嬶紝鐢熸垚 schema 鏍￠獙鐨勭粨鏋勫寲鐮旂┒鎶ュ憡銆?

## 鏍稿績鐗规€?

- **鍔ㄦ€佽瑙掕鍒?* 鈥?meta-planner 鏍规嵁 topic 鑷姩鐢熸垚 3-6 涓爺绌惰瑙掞紝鏃犻渶纭紪鐮?
- **鏍囩鍖归厤閫夋ā鍨?* 鈥?providers.json 澹版槑鑳藉姏鏍囩锛岀郴缁熸寜闇€姹傝嚜鍔ㄥ尮閰?- **绋嬪簭鍖?finalizer** 鈥?draft 鍐呭浠ｇ爜鐩村～ JSON锛孡LM 鍙敓鎴愮煭鍏冩暟鎹紝鏉滅粷鍐呭鍘嬬缉
- **姝ｆ枃鍘熺敓璇佹嵁铻嶅悎** 鈥?finalizer 瀵圭己灏戞鏂囧紩鐢ㄧ殑绔犺妭鍋氬眬閮ㄩ噸鍐欙紝鎶?`[E###]` 鍐欏叆璁鸿瘉鍙ワ紝鑰屼笉鏄拷鍔犲熬娉?- **v3 鍏变韩鐘舵€?Patch** 鈥?reviewer銆乿erifier銆乫inalizer 鐩存帴鎻愪氦 `WorkspacePatch`锛岀粡 reducer 钀芥垚 artifact銆乻ection銆乪vidence_link銆乮ssue 鍜?work_item
- **RunnableConfig 娉ㄥ叆** 鈥?鏍囧噯 LangGraph 妯″紡锛実raph 鏋勫缓涓€娆″彲澶嶇敤
- **Send 骞惰瀹归敊** 鈥?LangGraph Send API 瀹炵幇骞惰锛屾瘡涓瑙掔嫭绔?checkpoint锛屽崟涓け璐ヤ笉褰卞搷鍏朵粬
- **澶氬眰璐ㄩ噺闂ㄦ帶** 鈥?report 璐ㄩ噺闂?+ draft 棰勬 + verify ReAct agent + chain_check + coverage_audit
- **缁忛獙椹卞姩浼樺寲** 鈥?璁板綍姣忔 run 缁撴灉锛岃嚜鍔ㄦ帹瀵煎姩鎬佽鍒欙紙provider 鍙潬鎬ф儵缃氥€乪vidence 闃堝€硷級
- **鏂偣鎭㈠** 鈥?`--resume` 浠庝换鎰忛樁娈电户缁紝璺宠繃宸插畬鎴愮殑鏄傝吹 LLM 璋冪敤

## 蹇€熷紑濮?

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
cp .env.example .env            # 缂栬緫 API key
```

`.env` 蹇呭～锛堜粎 GPT 蹇呴渶锛屽叾浣欏彲閫夛級锛?
```ini
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_CHAT_MODEL_ID=gpt-4o
```


鎼滅储閫傞厤鍣紙鑷冲皯閰嶄竴涓級锛?
```ini
BING_API_KEY=xxx          # 鎴?
SEARCH_ENDPOINT=xxx       # 鎴栧鐢?GROK_API_KEY
```

### 鏂板紑鐮旂┒鏂瑰悜锛堝畬鏁存祦绋嬶級

```bash
# 1. 浜や簰寮忓璇濋厤缃?鈥?閫氳繃澶氳疆瀵硅瘽鐞嗚В鐮旂┒鏂瑰悜锛岃嚜鍔ㄧ敓鎴?project.yaml
python configure.py
python configure.py --reset  # 浠庨浂寮€濮嬶紙瑕嗙洊鐜版湁閰嶇疆锛?

# 2. 绉嶅瓙鐭ヨ瘑搴?鈥?浠?project.yaml 鎻愬彇鍏抽敭璇嶈嚜鍔ㄦ悳绱㈠叆搴?
python ingest.py --seed              # 榛樿 top_k=10
python ingest.py --seed --top-k 15   # 鏇村缁撴灉

# 3. 锛堝彲閫夛級鎵嬪姩琛ュ厖棰嗗煙鐭ヨ瘑
python ingest.py --search "鍏蜂綋璁烘枃鎴栨妧鏈叧閿瘝"
python ingest.py --text "浠绘剰鏂囨湰鍐呭"
python ingest.py --file notes.md
python ingest.py --dir ./papers/

# 4. 杩愯绠＄嚎
python main.py
```

鍒囨崲鍒板凡鏈夋柟鍚戯紙澶氶」鐩敮鎸侊級锛?
```bash
python workspace.py list              # 鏌ョ湅鎵€鏈夐」鐩?
python workspace.py switch <name>     # 鍒囨崲娲昏穬椤圭洰锛堣嚜鍔ㄥ垏 project.yaml + 鐭ヨ瘑搴擄級
python workspace.py create <name>     # 鍒涘缓鏂伴」鐩?
```

Prompt 妯℃澘鍦?`prompts.yaml`锛堝熀纭€璁炬柦锛夛紝鎹㈢爺绌舵柟鍚戞椂**鏃犻渶淇敼**銆傞鍩熼厤缃叏鍦?`project.yaml`銆?

### 杩愯

```bash
python main.py                                              # 瀹屾暣绠＄嚎
python main.py --resume                                     # 浠庢渶鏂?run 鐨?depth_gate 鎭㈠
python main.py --resume run-xxx --from finalize              # 鎸囧畾 run + 璧峰鑺傜偣
```

鍙仮澶嶈妭鐐癸細`report_depth_gate` `memory` `deep_analysis` `draft` `self_refine` `verify` `chain_check` `reviews` `finalize` `coverage_audit` `markdown`

## Pipeline 娴佺▼

```
START 鈫?meta_planner (鍔ㄦ€佽鍒?N 涓爺绌惰瑙?+ M 涓瘎瀹¤搴?
      鈫?[Send 脳N] generate_query (姣忎釜瑙嗚鐙珛瀹炰緥, 鐙珛 checkpoint)
      鈫?search (澶氶€傞厤鍣ㄥ苟琛屾悳绱?+ RRF 铻嶅悎)
      鈫?url_verify (鍙揪鎬?+ 鍐呭鎻愬彇 + 鏉ユ簮鍒嗙骇 + RAG 鍏ュ簱)
      鈫?[Send 脳N] write_report (姣忎釜瑙嗚鐙珛鎾板啓, 鍚?RAG 澧炲己妫€绱?
      鈫?depth_gate 鈹€鈹啋 augment (钖勫急鎶ュ憡澧炲己, 鍙惊鐜?
                    鈹斺啋 memory (璇佹嵁鍚堝苟 + RAG upsert)
      鈫?deep_analysis (浜ゅ弶瀵规瘮 + 鐭涚浘妫€娴?+ 璇佹嵁鍒嗛厤琛?
      鈫?draft 鈫?draft_gate 鈹€鈹啋 retry (瀛楁暟/寮曠敤/绔犺妭涓嶈揪鏍? 鏈€澶?娆?
                            鈹斺啋 self_refine (8 鏉℃鏌ユ竻鍗?
      鈫?verify (ReAct agent + evidence 宸ュ叿, 閫愭潯澹版槑鏍告煡)
      鈫?chain_check (鎺ㄧ悊閾惧畬鏁存€?DAG 楠岃瘉)
      鈫?[Send 脳M] run_review (姣忎釜璇勫瑙掑害鐙珛瀹炰緥)
      鈫?review_sync 鈫?finalize (绋嬪簭鍖?content 濉厖 + 绔犺妭绾ц瘉鎹瀺鍚?+ LLM 鐭厓鏁版嵁)
      鈫?coverage_audit (寮曠敤瑕嗙洊鐜?+ 姝ｆ枃鍘熺敓寮曠敤瀹¤ + NLI 鐩稿叧鎬?
      鈫?markdown 鈫?END
```

Send 骞惰锛氭煇涓瑙掑け璐ュ彧闇€閲嶈瘯璇ュ疄渚嬨€俤raft_gate 棰勬涓嶅悎鏍艰嚜鍔ㄦ墦鍥炰慨琛ワ紙闄勫け璐ュ師鍥狅級锛屼笉娴垂 self_refine token銆傛瘡娆?run 缁撴潫鍚庤嚜鍔?trace 鍒嗘瀽锛屽姣斿巻鍙插潎鍊艰緭鍑烘敼杩涘缓璁€?
## v3 鍏变韩鐘舵€佹灦鏋?
v3 鐨勬牳蹇冪姸鎬佷笉鍐嶄緷璧栨棫寮?`legacy` 瀛楀吀涓茶浼犻€掋€俙WorkspaceState` 鏄竴鍧楀叡浜粦鏉匡紝鍖呭惈 `queries`銆乣artifacts`銆乣sections`銆乣evidence_links`銆乣issues`銆乣work_items` 鍜?`patch_history`銆傝繍琛屾椂浼氫粠鍘熺敓 workspace 娲剧敓鏃?prompt 闇€瑕佺殑鎵佸钩杈撳叆锛屼絾涓嶄細鍐嶆妸 `legacy` 浣滀负鐘舵€佸瓧娈典繚瀛樸€?
`reviewer` 浼氭妸姣忎釜璇勫瑙掑害鍐欐垚涓€绛?review artifact锛屽苟鍦ㄥ彂鐜?evidence/completeness/risk 闂鏃跺垱寤?issue 涓?rewrite work item銆俙verifier` 浼氭妸鏍告煡鎶ュ憡鍐欐垚 verification artifact锛屽苟鎶?unsupported銆乸artial銆亀eak 绛夋牳鏌ョ粨璁鸿浆鎴?workspace issue銆俙finalizer` 浼氭妸 `final_plan` 鍐欐垚 final_plan artifact銆佺珷鑺?section銆佹鏂囧師鐢?evidence_link锛涚己灏戞鏂?`[E###]` 鐨勭珷鑺備細鐢熸垚 blocker issue锛岃€屼笉鏄潬 `key_findings` 鎴栧熬娉ㄩ€氳繃銆?
鎵€鏈?patch 閮界敱 `src/workspace_reducer.py` 缁熶竴搴旂敤銆俽educer 鍋?revision 妫€鏌ャ€佸啿绐?issue 鍒涘缓鍜?patch history 璁板綍锛沗src/graph.py` 璐熻矗浠?agent 杩斿洖涓墺绂诲唴閮?`_workspace_patches` 瀛楁锛屾妸鑺傜偣杈撳嚭鎶曞奖涓哄師鐢?patch锛屽苟閫氳繃浜嬪姟鍨?workspace store 钀藉埌鍏变韩鐘舵€佸悗閲嶇畻璐ㄩ噺蹇収銆?
## Provider 鑳藉姏鍖归厤绯荤粺

`providers.json` 瀹氫箟妯″瀷鍙婂叾 8 缁磋兘鍔涜瘎鍒嗭紙0-100锛夛細

```json
{
  "models": {
    "gpt": {"backend": "openai", "context_window": 128000},
    "claude": {"backend": "anthropic", "context_window": 200000},
    "gemini": {"backend": "openai", "context_window": 1000000}
  },
  "capability_rankings": {
    "reasoning": [
      {"model": "claude_thinking", "score": 98},
      {"model": "claude", "score": 95},
      {"model": "gpt", "score": 90}
    ],
    "structured_output": [{"model": "gpt", "score": 95}],
    "speed": [{"model": "gpt_nano", "score": 100}],
    "long_context": [{"model": "gemini", "score": 100}],
    "creativity": [{"model": "claude", "score": 95}],
    "cost_efficiency": [{"model": "gpt_nano", "score": 100}],
    "realtime": [{"model": "grok", "score": 100}],
    "grounding": [{"model": "gemini_search", "score": 100}]
  },
  "stage_requirements": {
    "meta_planner": {"reasoning": 0.7, "structured_output": 0.2, "creativity": 0.1},
    "verify": {"reasoning": 0.5, "structured_output": 0.4, "speed": 0.1}
  }
}
```

**8 缁磋兘鍔涙寚鏍?*锛?
- `reasoning` 鈥?娣卞害鎺ㄧ悊銆侀€昏緫閾俱€佺煕鐩炬娴?
- `structured_output` 鈥?JSON schema 閬靛畧銆佹牸寮忕ǔ瀹氭€?
- `speed` 鈥?鍝嶅簲閫熷害銆佸悶鍚愰噺
- `long_context` 鈥?闀挎枃鏈鐞嗚兘鍔?
- `creativity` 鈥?缁煎悎鍒涙柊銆佽瑙掑鏍锋€?
- `cost_efficiency` 鈥?鎬т环姣?
- `realtime` 鈥?瀹炴椂淇℃伅鑾峰彇鑳藉姏
- `grounding` 鈥?浜嬪疄鍑嗙‘鎬с€佸紩鐢ㄨ川閲?

**鑷姩鍖归厤閫昏緫**锛?
1. 姣忎釜 stage 澹版槑闇€姹傛潈閲嶏紙濡?verify: reasoning 0.5 + structured_output 0.4锛?
2. 绯荤粺璁＄畻姣忎釜妯″瀷鐨勫姞鏉冨緱鍒嗭細`score = 危(capability_score 脳 weight)`
3. 鑷姩閫夋嫨寰楀垎鏈€楂樼殑鍙敤妯″瀷
4. meta_planner 鍙负姣忎釜瑙嗚鎸囧畾涓嶅悓闇€姹傦紝绯荤粺鑷姩鍒嗛厤鏈€浼樻ā鍨?

**鍔ㄦ€佸彲闈犳€ц皟鏁?*锛?
- 姣忔杩愯璁板綍妯″瀷鎴愬姛/澶辫触
- 杩炵画澶辫触 鈫?涓存椂闄嶄綆鍙潬鎬ф潈閲?
- 缃戠粶鎭㈠鍚庢墜鍔ㄩ噸缃細淇敼 `providers.json` 涓殑 `_reliability` 瀛楁

## 鎺ㄧ悊閾句笌寮曠敤骞宠　

draft 闃舵寮哄埗瑕佹眰**鎺ㄧ悊閾句笌寮曠敤鐨勫钩琛?*锛?
- **寮曠敤瑕佹眰**锛氭瘡鑺?鈮? 涓?[E###]锛屽叏鏂?鈮?5 涓敮涓€寮曠敤
- **鎺ㄧ悊瑕佹眰**锛氭瘡 3 涓紩鐢ㄥ繀椤诲寘鍚?鈮? 涓帹鐞嗛摼
- **姝ｆ枃鍘熺敓寮曠敤瑕佹眰**锛氭渶缁堜富绔犺妭蹇呴』鍦?`final_plan.sections[].content` 鐨勬鏂囪璇佸彞涓嚜鐒跺嚭鐜?`[E###]`
- **鎺ㄧ悊閾剧被鍨?*锛?  - 浜ゅ弶寮曠敤锛?[E001] 鏄剧ず X锛岃€?[E005] 璇佹槑 Y锛岃〃鏄?Z..."
  - 鍥犳灉鎺ㄦ柇锛?鍥犱负 [E012] 纭珛 A锛屼笖 [E018] 鏄剧ず B 瀵艰嚧 C锛屽彲鎺ㄦ柇..."
  - 瀵规瘮缁煎悎锛?瀵规瘮 [E003] 鐨勬柟娉曚笌 [E009] 鐨勭粨鏋滐紝鎻ず..."
  - 鐭涚浘璋冨拰锛?铏界劧 [E007] 澹扮О X锛屼絾 [E015] 鎻愪緵鍙嶈瘉锛屽彲閫氳繃...璋冨拰"

**璐ㄩ噺鏍囧噯**锛?0 涓紩鐢ㄦ棤鎺ㄧ悊 < 5 涓紩鐢ㄦ湁娣卞害缁煎悎

## 姝ｆ枃鍘熺敓璇佹嵁寮曠敤

`final_plan.sections[].key_findings` 浠嶄繚鐣欎负缁撴瀯鍖栨憳瑕佸拰绱㈠紩锛屼絾涓嶅啀浣滀负绔犺妭姝ｆ枃璇佹嵁閫氳繃鏉′欢銆傛渶缁堢珷鑺傜殑璇佹嵁寮曠敤蹇呴』鍐欏叆 `content` 鐨勮嚜鐒惰璇佸彞锛屼緥濡傗€滅敱浜庢煇鏉ユ簮鏄剧ず浜嗗叧閿害鏉燂紝鍥犳璇ユ柟妗堝簲浼樺厛閲囩敤淇濆畧璺緞 [E012]鈥濄€?
finalizer 浼氫负缂哄皯姝ｆ枃寮曠敤鎴栧紩鐢ㄨ繃寮辩殑绔犺妭鏋勫缓鍊欓€夎瘉鎹寘锛岀粨鍚?evidence_table銆乨eep_analysis銆乸erspective reports銆乺eview 鎵硅瘎鐐瑰仛涓€娆＄珷鑺傜骇灞€閮ㄩ噸鍐欍€傞噸鍐欏彧鏀圭珷鑺傛鏂囷紝涓嶆敼鏍囬鍜岀珷鑺傛剰鍥撅紱濡傛灉閲嶅啓澶辫触锛岀郴缁熶繚鐣欏師绔犺妭骞惰 `coverage_audit` 鏆撮湶 blocker锛岃€屼笉鏄拷鍔?`Section evidence:` 灏炬敞浼€氳繃銆?
`coverage_audit.final_plan_section_quality` 浼氬尯鍒嗭細

- `native_content_citation_count`锛氭鏂?`content` 涓殑鍘熺敓 `[E###]` 寮曠敤
- `summary_citation_count`锛歚key_findings`銆乣Section evidence:` 绛夋憳瑕佹垨鍚庤ˉ寮曠敤
- `auto_only_section_count`锛氬彧鏈夋憳瑕?鍚庤ˉ寮曠敤銆佹病鏈夋鏂囧師鐢熷紩鐢ㄧ殑绔犺妭鏁?
姣忎釜鏈€缁堢珷鑺傝嚦灏戦渶瑕?1 涓鏂囧師鐢?`[E###]`锛?00 瀛椾互涓婄珷鑺傜洰鏍囪嚦灏?2 涓€備綆浜庣洰鏍囦細璁板綍 warning锛屽畬鍏ㄧ己灏戞鏂囧師鐢熷紩鐢ㄤ細闃绘鏀舵暃銆?
## 瑙嗚瑙勫垝鍘熷垯

meta_planner 閬靛惊**鐙珛鎬?+ 瑕嗙洊闈?*鍙岄噸绾︽潫锛?

**鐙珛鎬?*锛?
- 瑙嗚闂存悳绱㈠叧閿瘝閲嶅彔 <30%
- 閬垮厤寮曠敤鐩稿悓璁烘枃闆?
- 姣忎釜瑙嗚鑷寘鍚紝涓嶄緷璧栧叾浠栬瑙掔粨鏋?

**瑕嗙洊闈?*锛?
- 瑕嗙洊涓婚鐨?*瀹為檯瀛樺湪涓旈噸瑕?*鐨勭淮搴?
- 涓嶅己琛屽鐢ㄩ€氱敤鍒嗙被锛堢悊璁?瀹炶返銆佸鏈?宸ヤ笟锛?
- 鍙垱寤鸿兘閫氳繃缃戠粶鎼滅储鎵惧埌瓒冲璇佹嵁鐨勮瑙?
- 瑙勫垝鍓嶈嚜闂細"璇诲畬鎵€鏈夋姤鍛婅兘鍚︾悊瑙ｅ叧閿柟闈紵"

## 鍏抽敭鏂囦欢

| 鏂囦欢 | 鑱岃矗 |
|------|------|
| `providers.json` | 妯″瀷瀹氫箟 + 8 缁磋兘鍔涜瘎鍒?+ stage 闇€姹傛潈閲?|
| `project.yaml` | 鐮旂┒棰嗗煙閰嶇疆锛坱opic, constraints, roles, specs锛?|
| `prompts.yaml` | 鎵€鏈?prompt 妯℃澘锛堝熀纭€璁炬柦锛屾崲鏂瑰悜涓嶇敤鏀癸級 |
| `src/graph.py` | StateGraph + Send fan-out + WorkspacePatch 搴旂敤妗ユ帴 |
| `src/workspace_state.py` | v3 鍏变韩榛戞澘 schema锛歛rtifact銆乻ection銆乪vidence_link銆乮ssue銆亀ork_item銆乸atch history |
| `src/workspace_reducer.py` | `WorkspacePatch` reducer锛歳evision 妫€鏌ャ€佸啿绐?issue銆佸璁¤建杩?|
| `src/workspace_patches.py` | reviewer/verifier/finalizer 杈撳嚭鍒?`WorkspacePatch` 鐨勬瀯閫犲櫒 |
| `src/models.py` | Pydantic v2 杈撳嚭 schema锛坄ResearchPlan`锛?|
| `src/agents/meta_planner.py` | 鍔ㄦ€佽瑙掕鍒?+ 鏍囩闇€姹傚０鏄?|
| `src/agents/researcher.py` | Send worker: `generate_query_node` + `write_report_node`锛堝崟瑙嗚锛?|
| `src/agents/finalizer.py` | 绋嬪簭鍖?draft鈫扟SON + 绔犺妭绾ф鏂囪瘉鎹瀺鍚?+ LLM 鐭厓鏁版嵁 |
| `src/agents/providers.py` | ProviderRegistry + 鏍囩鍖归厤锛堝惈缁忛獙鍙潬鎬ф儵缃氾級 |
| `src/agents/verifier.py` | ReAct agent + evidence 宸ュ叿閫愭潯鏍告煡 |
| `src/nodes/draft_gate.py` | draft 绋嬪簭鍖栭妫€锛堝瓧鏁?寮曠敤/绔犺妭锛夛紝涓嶅悎鏍兼墦鍥炰慨琛?|
| `src/nodes/coverage_audit.py` | evidence 鍒╃敤鐜囥€佸紩鐢ㄧ浉鍏虫€с€乫inal_plan 绔犺妭姝ｆ枃寮曠敤瀹¤ |
| `src/experience.py` | 缁忛獙瀛樺偍 + trace 鍒嗘瀽 + 鍔ㄦ€佽鍒欐帹瀵?|
| `src/policy.py` | 绛栫暐杩愯鏃讹細纭鍒?/ 杞鍒?/ 缁忛獙鍔ㄦ€佽鍒?|
| `src/context.py` | 涓婁笅鏂囬绠楃鐞嗭紙token 浼扮畻 + evidence 瑁佸壀锛?|
| `src/tools/` | Agent 宸ュ叿锛歴earch_web, query_rag, verify_url, evidence 鏌ヨ |

## RAG 澧炲己

Pipeline 鍐呯疆 5 灞?RAG 澧炲己锛屾瘡娆℃绱㈣嚜鍔ㄦ墽琛屽畬鏁存祦绋嬶細

```
query 鈫?HyDE(鐢熸垚浼瓟妗堟枃妗? + expand(5涓彉浣?  鈫?骞惰锛?涓猺ound trip
      鈫?澶氳矾妫€绱㈠悎骞跺幓閲?
      鈫?context window(鍙栫浉閭?chunk 淇濈暀涓婁笅鏂?
      鈫?cross-encoder rerank
      鈫?GPT compress 涓鸿仛鐒︽憳瑕?
```

| 灞?| 鍔熻兘 | 瑙﹀彂鏃舵満 |
|----|------|---------|
| 瀛樺叆鎽樿 | 闀挎枃鏈?GPT 鍘嬬缉涓哄瘑闆嗘憳瑕佸悗鍏ュ簱锛?00 璇嶏級 | url_verify / memory / ingest |
| HyDE | 鐢熸垚鍋囪绛旀娈佃惤锛?00-400 璇嶏級锛岀敤鍏?embedding 妫€绱?| report / memory |
| 鏌ヨ鎵╁睍 | 鍗曟潯 query 鈫?5 涓瑙掑害鍙樹綋 鈫?鍒嗗埆妫€绱?| report / memory |
| 涓婁笅鏂囧寮?| 鍛戒腑 chunk 鍓嶅悗鐩搁偦鍧椾竴璧疯繑鍥烇紝淇濈暀璁鸿瘉杩炶疮鎬?| report / memory |
| 缁撴灉鍘嬬缉 | 澶氭潯 hits 鈫?GPT 鍚堝苟涓鸿仛鐒︽憳瑕侊紙800 璇嶏級 | report / memory |

**浼樺寲閰嶇疆**锛堥拡瀵?GPT-5.4-nano 绛夊揩閫熸ā鍨嬶級锛?
- Chunk 澶у皬锛?500 瀛楃锛坥verlap 200锛?
- 骞跺彂搴︼細20 涓苟琛屾憳瑕佷换鍔?
- 杈撳嚭闀垮害锛氭憳瑕?500 璇嶃€丠yDE 300-400 璇嶃€佸帇缂?800 璇?

鐭ヨ瘑搴撶鐞嗭細
```bash
python ingest.py --seed                    # 浠?project.yaml 鑷姩鎻愬彇绉嶅瓙鏌ヨ
python ingest.py --search "鍏抽敭璇?          # 鎼滅储瀵煎叆
python ingest.py --text "浠绘剰鏂囨湰"          # 鎵嬪姩瀵煎叆
python ingest.py --query "鏌ヨ" --top-k 5  # 妫€绱㈡祴璇?
python ingest.py --stats                   # 缁熻
```

## License

MIT

## Repository layout

```text
.
|-- main.py                 # Pipeline CLI entrypoint
|-- configure.py            # project.yaml configuration assistant
|-- ingest.py               # Search/text/file ingestion CLI
|-- workspace.py            # Project switching CLI
|-- src/                    # Application package
|   |-- agents/             # Agent stage implementations
|   |-- nodes/              # Graph helper nodes and gates
|   |-- adapters/           # File/Postgres persistence adapters
|   |-- ports/              # Persistence interfaces
|   |-- search/             # Search adapter and reranking code
|   `-- tools/              # Search/RAG/evidence tools
|-- tests/                  # Script-style smoke and integration tests
|-- docs/                   # Audit, design, and explanatory notes
|-- scripts/                # Maintenance helper scripts
|-- data/                   # Local RAG/search data, generated
|-- projects/               # Per-project run state, generated
`-- project.yaml            # Active project configuration
```
