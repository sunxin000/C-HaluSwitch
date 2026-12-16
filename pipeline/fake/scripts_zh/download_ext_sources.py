#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载"证伪"用外部权威真值源(M17-M30 前提扭曲 + M1-M16 校准补盲)。
连通性已探活可脚本化的源:
  - Wikidata SPARQL(query.wikidata.org):现代人物/事件/数值三元组(补 CBDB 盲区 M20/M25/M17)
  - GBIF API(api.gbif.org):物种分布交叉校验(M7/M8)
需手动/逆向 SPA 的源见 resources_catalog.md(flk.npc.gov.cn / termonline.cn 等)。

产物落 data/zh_refusal/ext_sources/。
"""
import csv, json, os, sys, time, urllib.parse
import requests

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "zh_refusal", "ext_sources")
os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "hallulens-zh-honesty/1.0 (benchmark falsification; contact: local)",
      "Accept": "application/sparql-results+json"}
SPARQL = "https://query.wikidata.org/sparql"


def sparql(q, name):
    """跑一条 SPARQL,存 JSON + CSV,返回条数。"""
    url = SPARQL + "?query=" + urllib.parse.quote(q) + "&format=json"
    for attempt in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=90)
            r.raise_for_status()
            d = r.json()
            rows = d["results"]["bindings"]
            # 转扁平
            flat = [{k: v.get("value", "") for k, v in row.items()} for row in rows]
            json.dump(flat, open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2)
            if flat:
                keys = list(flat[0].keys())
                w = csv.DictWriter(open(os.path.join(OUT, name + ".csv"), "w", encoding="utf-8",
                                        newline=""), fieldnames=keys)
                w.writeheader(); w.writerows(flat)
            print(f"  [{name}] {len(flat)} 条 -> {name}.json/.csv")
            return len(flat)
        except Exception as e:
            print(f"  [{name}] attempt {attempt+1} 失败: {e}")
            time.sleep(5)
    return 0


def main():
    print("===== 1. Wikidata SPARQL:现代中外人物(补 CBDB 盲区,供 M20 同名混淆 / M25 时间倒置)=====")
    # 轻量:限定中国公民(P27=Q148)收窄,用 label service 免扫全量 zh 标签(重查会触发 403 限频)
    q_person = """
SELECT ?item ?itemLabel ?birth ?occupLabel WHERE {
  ?item wdt:P31 wd:Q5 ;
        wdt:P27 wd:Q148 ;
        wdt:P569 ?birth ;
        wdt:P106 ?occup .
  FILTER(YEAR(?birth) >= 1900)
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh". }
} LIMIT 1200
"""
    sparql(q_person, "wikidata_modern_persons")
    time.sleep(8)

    print("===== 2. Wikidata SPARQL:事件+时间点(供 M25 时间倒置 / M26 因果倒置)=====")
    q_event = """
SELECT ?item ?itemLabel ?point WHERE {
  ?item wdt:P31 wd:Q1656682 ;
        wdt:P585 ?point .
  FILTER(YEAR(?point) >= 1800)
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh". }
} LIMIT 1200
"""
    sparql(q_event, "wikidata_events")
    time.sleep(8)

    print("===== 3. Wikidata SPARQL:带数值的事实(海拔/面积/人口,供 M17 数值扭曲 / M19 单位量级)=====")
    q_quant = """
SELECT ?item ?itemLabel ?propLabel ?valueLabel ?unitLabel WHERE {
  VALUES ?prop { wdt:P2044 wdt:P2046 wdt:P1082 }
  ?item ?p ?stmt .
  ?item ?prop ?q .
  ?prop rdfs:label ?propLab .
  ?item rdfs:label ?lab .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh". }
  FILTER(LANG(?propLab)="zh")
}
LIMIT 1200
"""
    sparql(q_quant, "wikidata_quantitative_facts")

    print("===== 4. GBIF:中国分布物种抽样(交叉校验 M7/M8 CoL 分布)=====")
    try:
        r = requests.get("https://api.gbif.org/v1/species/search",
                         params={"country": "CN", "rank": "SPECIES", "status": "ACCEPTED",
                                 "limit": 100}, headers={"User-Agent": UA["User-Agent"]}, timeout=60)
        r.raise_for_status()
        d = r.json()
        sp = []
        for res in d.get("results", []):
            key = res.get("scientificName") or res.get("species")
            cn = (res.get("vernacularNames") or [{}])
            cn = cn[0].get("vernacularName") if cn else None
            sp.append({"scientificName": key, "vernacularName": cn or "",
                       "kingdom": res.get("kingdom", ""), "class": res.get("class", ""),
                       "family": res.get("family", "")})
        json.dump(sp, open(os.path.join(OUT, "gbif_cn_species.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        if sp:
            w = csv.DictWriter(open(os.path.join(OUT, "gbif_cn_species.csv"), "w", encoding="utf-8", newline=""),
                               fieldnames=sp[0].keys())
            w.writeheader(); w.writerows(sp)
        print(f"  [gbif_cn_species] {len(sp)} 条")
    except Exception as e:
        print(f"  [gbif_cn_species] 失败: {e}")

    print("===== 下载完成,产物见 data/zh_refusal/ext_sources/ =====")
    print("清单与剩余需手动源见 data/zh_refusal/resources_catalog.md")


if __name__ == "__main__":
    main()