# 2026 OpenF1 data availability

- Race sessions listed by the API: 25
- Sessions marked cancelled by OpenF1: 2
- Sessions with all required endpoints and a finished race date: 23
- Required endpoints: laps, stints, pit, drivers.
- Weather, race-control, position, and starting-grid are recorded as available or empty below; these optional endpoints are not silently synthesized.

| Round | Grand Prix | OpenF1 meeting name | Country | Location | Circuit | Start | Finished | Cancelled | Calendar anomaly | Laps | Stints | Pit | Weather | Race control | Position | Grid | Drivers | Evaluated | Exclusion reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.0 | FORMULA 1 QATAR AIRWAYS AUSTRALIAN GRAND PRIX 2026 | Australian Grand Prix | Australia | Melbourne | Melbourne | 2026-03-08T04:00:00+00:00 | True | False | False | 1008 | 53 | 26 | 148 | 169 | 531 | 0 | 22 | True |  |
| 2.0 | FORMULA 1 HEINEKEN CHINESE GRAND PRIX 2026 | Chinese Grand Prix | China | Shanghai | Shanghai | 2026-03-15T07:00:00+00:00 | True | False | False | 924 | 41 | 19 | 152 | 88 | 524 | 0 | 22 | True |  |
| 3.0 | FORMULA 1 ARAMCO JAPANESE GRAND PRIX 2026 | Japanese Grand Prix | Japan | Suzuka | Suzuka | 2026-03-29T05:00:00+00:00 | True | False | False | 1108 | 51 | 29 | 156 | 49 | 445 | 0 | 22 | True |  |
|  | FORMULA 1 GULF AIR BAHRAIN GRAND PRIX 2026 | Bahrain Grand Prix | Bahrain | Sakhir | Sakhir | 2026-04-12T15:00:00+00:00 | True | True | True | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | False | race session marked cancelled by OpenF1; missing required endpoint data: laps; missing required endpoint data: stints; missing required endpoint data: drivers; missing required endpoint data: pit |
|  | FORMULA 1 STC SAUDI ARABIAN GRAND PRIX 2026 | Saudi Arabian Grand Prix | Saudi Arabia | Jeddah | Jeddah | 2026-04-19T17:00:00+00:00 | True | True | False | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | False | race session marked cancelled by OpenF1; missing required endpoint data: laps; missing required endpoint data: stints; missing required endpoint data: drivers; missing required endpoint data: pit |
| 4.0 | FORMULA 1 CRYPTO.COM MIAMI GRAND PRIX 2026 | Miami Grand Prix | United States | Miami Gardens | Miami | 2026-05-03T17:00:00+00:00 | True | False | False | 1042 | 44 | 22 | 168 | 178 | 550 | 0 | 22 | True |  |
| 5.0 | FORMULA 1 LENOVO GRAND PRIX DU CANADA 2026 | Canadian Grand Prix | Canada | Montréal | Montreal | 2026-05-24T20:00:00+00:00 | True | False | False | 1212 | 56 | 34 | 160 | 287 | 470 | 0 | 22 | True |  |
| 6.0 | FORMULA 1 LOUIS VUITTON GRAND PRIX DE MONACO 2026 | Monaco Grand Prix | Monaco | Monte Carlo | Monte Carlo | 2026-06-07T13:00:00+00:00 | True | False | False | 1452 | 108 | 86 | 208 | 269 | 291 | 0 | 22 | True |  |
| 7.0 | FORMULA 1 MSC CRUISES GRAN PREMIO DE BARCELONA-CATALUNYA 2026 | Barcelona Grand Prix | Spain | Barcelona | Catalunya | 2026-06-14T13:00:00+00:00 | True | False | False | 1241 | 70 | 48 | 150 | 179 | 613 | 0 | 22 | True |  |
| 8.0 | FORMULA 1 LENOVO AUSTRIAN GRAND PRIX 2026 | Austrian Grand Prix | Austria | Spielberg | Spielberg | 2026-06-28T13:00:00+00:00 | True | False | False | 1342 | 63 | 41 | 149 | 213 | 499 | 0 | 22 | True |  |
| 9.0 | FORMULA 1 PIRELLI BRITISH GRAND PRIX 2026 | British Grand Prix | United Kingdom | Silverstone | Silverstone | 2026-07-05T14:00:00+00:00 | True | False | False | 1114 | 73 | 51 | 156 | 250 | 467 | 0 | 22 | True |  |
| 10.0 | FORMULA 1 MOËT & CHANDON BELGIAN GRAND PRIX 2026 | Belgian Grand Prix | Belgium | Spa-Francorchamps | Spa-Francorchamps | 2026-07-19T13:00:00+00:00 | True | False | False | 875 | 51 | 28 | 146 | 151 | 443 | 0 | 22 | True |  |
| 11.0 | FORMULA 1 AWS HUNGARIAN GRAND PRIX 2026 | Hungarian Grand Prix | Hungary | Budapest | Hungaroring | 2026-07-26T13:00:00+00:00 | True | False | False | 1432 | 67 | 45 | 156 | 81 | 536 | 0 | 22 | True |  |
| 12.0 | FORMULA 1 HEINEKEN DUTCH GRAND PRIX 2026 | Dutch Grand Prix | Netherlands | Zandvoort | Zandvoort | 2026-08-23T13:00:00+00:00 | True | False | False | 1372 | 87 | 65 | 191 | 333 | 608 | 0 | 22 | True |  |
| 13.0 | FORMULA 1 PIRELLI GRAN PREMIO D’ITALIA 2026 | Italian Grand Prix | Italy | Monza | Monza | 2026-09-06T13:00:00+00:00 | True | False | False | 1055 | 52 | 30 | 176 | 158 | 678 | 0 | 22 | True |  |
| 14.0 | FORMULA 1 TAG HEUER GRAN PREMIO DE ESPAÑA 2026 | Spanish Grand Prix | Spain | Madrid | Madring | 2026-09-13T13:00:00+00:00 | True | False | False | 1109 | 47 | 25 | 161 | 185 | 254 | 0 | 22 | True |  |
| 15.0 | FORMULA 1 QATAR AIRWAYS AZERBAIJAN GRAND PRIX 2026 | Azerbaijan Grand Prix | Azerbaijan | Baku | Baku | 2026-09-26T11:00:00+00:00 | True | False | False | 983 | 58 | 36 | 168 | 141 | 311 | 0 | 22 | True |  |
| 16.0 | FORMULA 1 GULF AIR BAHRAIN GRAND PRIX IN MALAYSIA 2026 | Bahrain Grand Prix | Bahrain | Kuala Lumpur | Kuala Lumpur | 2026-10-04T07:00:00+00:00 | True | False | True | 1145 | 97 | 73 | 254 | 328 | 880 | 0 | 22 | True |  |
| 17.0 | FORMULA 1 SINGAPORE AIRLINES SINGAPORE GRAND PRIX 2026 | Singapore Grand Prix | Singapore | Marina Bay | Singapore | 2026-10-11T12:00:00+00:00 | True | False | False | 1240 | 47 | 25 | 160 | 155 | 396 | 0 | 22 | True |  |
| 18.0 | FORMULA 1 MSC CRUISES UNITED STATES GRAND PRIX 2026 | United States Grand Prix | United States | Austin | Austin | 2026-10-25T20:00:00+00:00 | True | False | False | 1166 | 54 | 32 | 159 | 173 | 455 | 0 | 22 | True |  |
| 19.0 | FORMULA 1 GRAN PREMIO DE LA CIUDAD DE MÉXICO 2026 | Mexico City Grand Prix | Mexico | Mexico City | Mexico City | 2026-11-01T20:00:00+00:00 | True | False | False | 1369 | 80 | 67 | 205 | 169 | 557 | 0 | 22 | True |  |
| 20.0 | FORMULA 1 MSC CRUISES GRANDE PRÊMIO DE SÃO PAULO 2026 | São Paulo Grand Prix | Brazil | São Paulo | Interlagos | 2026-11-08T17:00:00+00:00 | True | False | False | 1437 | 80 | 58 | 160 | 212 | 576 | 0 | 22 | True |  |
| 21.0 | FORMULA 1 HEINEKEN LAS VEGAS GRAND PRIX 2026 | Las Vegas Grand Prix | United States | Las Vegas | Las Vegas | 2026-11-22T04:00:00+00:00 | True | False | False | 989 | 45 | 23 | 148 | 110 | 708 | 0 | 22 | True |  |
| 22.0 | FORMULA 1 QATAR AIRWAYS QATAR GRAND PRIX 2026 | Qatar Grand Prix | Qatar | Lusail | Lusail | 2026-11-29T16:00:00+00:00 | True | False | False | 1135 | 63 | 41 | 144 | 131 | 686 | 0 | 22 | True |  |
| 23.0 | FORMULA 1 ETIHAD AIRWAYS ABU DHABI GRAND PRIX 2026 | Abu Dhabi Grand Prix | United Arab Emirates | Yas Marina | Yas Marina Circuit | 2026-12-06T13:00:00+00:00 | True | False | False | 1157 | 58 | 36 | 151 | 163 | 605 | 0 | 22 | True |  |
