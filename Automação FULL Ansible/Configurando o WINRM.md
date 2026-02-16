
#cRIANDO_USER
net user ansibleadmin SenhaForte123! /add
net localgroup Administradores ansibleadmin /add



#Criando_Cert
$cert = New-SelfSignedCertificate `
  -DnsName "frodowin","10.0.0.11" `
  -CertStoreLocation Cert:\LocalMachine\My

#Pegando_Thumbprint_Code
$cert.Thumbprint

#Anexando_Code
winrm create winrm/config/Listener?Address=*+Transport=HTTPS "@{Hostname=`"frodowin`";CertificateThumbprint=`"FEF1E9E692FA6196702E9D899769A97FFA3D1D7C`"}"



winrm enumerate winrm/config/listener

#Criando_regra_firewall
New-NetFirewallRule `
  -Name "WinRM-HTTPS-5986" `
  -DisplayName "WinRM HTTPS (5986)" `
  -Enabled True `
  -Profile Any `
  -Direction Inbound `
  -Action Allow `
  -Protocol TCP `
  -LocalPort 5986




Get-NetFirewallRule -Name "WinRM-HTTPS-5986"



#Doc_Ansible_playbooks_windows
https://docs.ansible.com/projects/ansible/latest/collections/ansible/windows/index.html