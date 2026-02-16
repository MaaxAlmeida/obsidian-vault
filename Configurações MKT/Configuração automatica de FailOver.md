
/system script add name=FAILOVER-ETHER1-ETHER2 policy=read,write,test


/system script edit [find name="FAILOVER-ETHER1-ETHER2"] source



**Cole isso!**

:log info "=== INICIANDO CONFIGURACAO DE FAILOVER ==="

:local ifPrimary "ether1"
:local ifBackup  "ether2"

:local testPrimary "1.1.1.1"
:local testBackup  "8.8.8.8"

/ip route
remove [find comment="CHECK-PRIMARY"]
remove [find comment="CHECK-BACKUP"]
remove [find comment="DEFAULT-PRIMARY"]
remove [find comment="DEFAULT-BACKUP"]

/ip firewall nat
remove [find comment="NAT-PRIMARY"]
remove [find comment="NAT-BACKUP"]

:if ([:len [/ip dhcp-client find interface=$ifPrimary]] = 0) do={
    /ip dhcp-client add interface=$ifPrimary add-default-route=no use-peer-dns=no disabled=no
}

:if ([:len [/ip dhcp-client find interface=$ifBackup]] = 0) do={
    /ip dhcp-client add interface=$ifBackup add-default-route=no use-peer-dns=no disabled=no
}

/ip route
add dst-address=$testPrimary gateway=$ifPrimary scope=10 target-scope=10 comment="CHECK-PRIMARY"
add dst-address=$testBackup  gateway=$ifBackup  scope=10 target-scope=10 comment="CHECK-BACKUP"

/ip route
add dst-address=0.0.0.0/0 gateway=$testPrimary distance=1 check-gateway=ping comment="DEFAULT-PRIMARY"
add dst-address=0.0.0.0/0 gateway=$testBackup  distance=2 check-gateway=ping comment="DEFAULT-BACKUP"

/ip firewall nat
add chain=srcnat out-interface=$ifPrimary action=masquerade comment="NAT-PRIMARY"
add chain=srcnat out-interface=$ifBackup  action=masquerade comment="NAT-BACKUP"

/ip settings
set rp-filter=loose tcp-syncookies=yes

:log info "=== FAILOVER CONFIGURADO COM SUCESSO ==="

**Execute o Script!**
/system script run FAILOVER-ETHER1-ETHER2











# Este aparentemente funciona melhor!





:if ([:len [/ip/dhcp-client find where interface="ether1"]]=0) do={ /ip/dhcp-client add interface="ether1" add-default-route=yes default-route-distance=1 use-peer-dns=no; } else={ /ip/dhcp-client set [find where interface="ether1"] add-default-route=yes default-route-distance=1 use-peer-dns=no; };

/ip/address remove [find where interface="ether2"];
/ip/address add address=[IP_ETHER2]/24 interface="ether2" comment="WAN2";

/ip/route remove [find where comment="WAN2-default"];
/ip/route add dst-address=0.0.0.0/0 gateway=[ip_gateway_ether2] distance=2 check-gateway=ping comment="WAN2-default";

:if ([/ip/firewall/nat print count-only where chain=srcnat action=masquerade out-interface="ether1"]=0) do={ /ip/firewall/nat add chain=srcnat action=masquerade out-interface="ether1" comment="WAN1-masq"; };
:if ([/ip/firewall/nat print count-only where chain=srcnat action=masquerade out-interface="ether2"]=0) do={ /ip/firewall/nat add chain=srcnat action=masquerade out-interface="ether2" comment="WAN2-masq"; };

/tool/netwatch remove [find where host=8.8.8.8];
/tool/netwatch add host=8.8.8.8 interval=00:00:10 timeout=2s comment="WAN failover" \
  up-script="/ip/dhcp-client set [find where interface=\"ether1\"] default-route-distance=1; /ip/route set [find where comment=\"WAN2-default\"] distance=2;" \
  down-script="/ip/dhcp-client set [find where interface=\"ether1\"] default-route-distance=10; /ip/route set [find where comment=\"WAN2-default\"] distance=1;";