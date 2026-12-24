# Install Kodi Tegra on NVIDIA SHIELD TV

[Back to the Kodi Tegra README](../README.md) · [NVIDIA SHIELD TV Pro User Guide](https://www.nvidia.com/en-us/shield/support/shield-tv-pro/)

Download the Kodi Tegra **Android ARM64 (`arm64-v8a`) APK** from your chosen release. The commands below use `kodiapp-arm64-v8a-release.apk` as the filename. Replace it with the name or path of your APK if it differs.

| Method | How it works |
| --- | --- |
| [SMB over the local network](#smb-over-the-local-network) | Copy the APK from your computer and open it on SHIELD. |
| [USB flash drive](#usb-flash-drive) | Copy the APK to a flash drive and open it on SHIELD. |
| [Direct USB file transfer](#direct-usb-file-transfer) | Copy the APK over a USB data cable and open it on SHIELD. |
| [ADB over the network](#adb-over-the-network) | Install from your computer over Wi-Fi or Ethernet. |
| [ADB over USB](#adb-over-usb) | Install from your computer over a USB data cable. |

## SMB over the local network

1. Put your computer and SHIELD on the same local network.
2. On SHIELD, go to **Settings → Device Preferences → Storage → Transfer files over local network** and turn it on. Note the IP address, username, and password shown on the TV.
3. Open the share in your computer's file manager. On Windows, enter `\\192.168.1.50` in File Explorer. On macOS, use **Finder → Go → Connect to Server** and enter `smb://192.168.1.50`. Replace the example address with your SHIELD's IP and sign in with the credentials shown on the TV.
4. Copy the APK to `Download` on the SHIELD's internal storage, then [open it on SHIELD](#open-the-apk-on-shield).

[NVIDIA Support — How to share SHIELD TV folders with a PC](https://nvidia.custhelp.com/app/answers/detail/a_id/4172)

## USB flash drive

1. Copy the APK to a USB flash drive and plug it into SHIELD. If prompted, keep the drive as removable storage.
2. On SHIELD, find the APK on the drive and [open it using a file manager](#open-the-apk-on-shield).

[NVIDIA SHIELD TV Pro User Guide — Connecting Storage to Your SHIELD (section 21)](https://www.nvidia.com/en-us/shield/support/shield-tv-pro/#:~:text=Connecting%20Storage%20to%20Your%20SHIELD)

## Direct USB file transfer

1. Use the cable and SHIELD port listed under [USB ports and cables](#usb-ports-and-cables).
2. On SHIELD, enable **Settings → Device Preferences → Storage → Transfer files to a computer using USB**. Older firmware may call this option **Using USB**.
3. Connect the cable. On Windows, open **SHIELD Android TV** in File Explorer and copy the APK to `Download` on its internal storage. Then [open the APK on SHIELD](#open-the-apk-on-shield).

[NVIDIA SHIELD TV Pro User Guide — How to Transfer Content to SHIELD (section 24)](https://www.nvidia.com/en-us/shield/support/shield-tv-pro/#:~:text=How%20to%20Transfer%20Content%20to%20SHIELD)

## Open the APK on SHIELD

Open the `.apk` file in a file manager on SHIELD. If Android asks for permission, select **Settings** on the prompt and enable **Allow from this source** for that file manager. Return to the APK and select **Install**. On SHIELD, you can also find the per-app permission under **Settings → Apps → Security & Restrictions → Unknown sources**. The exact labels can vary with SHIELD Experience versions.

[Android Developers — Permission to install unknown apps](https://developer.android.com/distribute/marketing-tools/alternative-distribution#unknown-sources)

## Enable Developer options for ADB

1. On SHIELD, open **Settings → Device Preferences → About**.
2. Highlight **Build** and press the remote's Select button seven times. When the developer message appears, go back to **Device Preferences → Developer options**.
3. On your computer, download and extract [Android SDK Platform-Tools](https://developer.android.com/tools/releases/platform-tools). Put `adb` on your `PATH` or run the commands from the extracted folder using `./adb` on macOS or Linux and `.\adb.exe` in PowerShell.

[NVIDIA Support — Enable developer options and USB debugging on SHIELD](https://nvidia.custhelp.com/app/answers/detail/a_id/4367) · [Android Developers — Configure developer options](https://developer.android.com/studio/debug/dev-options)

## ADB over the network

1. With your computer and SHIELD on the same local network, turn on **Network debugging** in [Developer options](#enable-developer-options-for-adb). Use the IP address and port shown on SHIELD. The usual port for this SHIELD option is `5555`.
2. On your computer, connect to that address. Accept the debugging prompt on the TV if it appears, and check that SHIELD is listed as `device` before installing.

   ```sh
   adb connect 192.168.1.50:5555
   adb devices -l
   adb -s 192.168.1.50:5555 install -r "kodiapp-arm64-v8a-release.apk"
   adb disconnect 192.168.1.50:5555
   ```

3. Once the install reports `Success`, you can turn off **Network debugging** on SHIELD.

If your firmware has no **Network debugging** switch, you can start TCP mode from an authorized [USB ADB connection](#adb-over-usb). Run `adb -d tcpip 5555`, unplug the USB cable, then use the network commands above. To return to USB mode afterward, run `adb -s 192.168.1.50:5555 usb` before disconnecting from ADB.

[NVIDIA SHIELD TV Pro User Guide — Find the SHIELD IP address (section 19)](https://www.nvidia.com/en-us/shield/support/shield-tv-pro/#:~:text=About%20SHIELD%20Screen) · [Android Developers — Connect ADB over Wi-Fi or TCP/IP](https://developer.android.com/tools/adb#connect-to-a-device-over-wi-fi)

## ADB over USB

1. Turn on **USB debugging** in [Developer options](#enable-developer-options-for-adb).
2. Connect SHIELD to your computer using the correct [USB port and data cable](#usb-ports-and-cables). If Windows does not detect the ADB interface, check [NVIDIA's SHIELD USB drivers](https://developer.nvidia.com/shield-open-source).
3. Accept the debugging prompt on the TV. Once `adb devices -l` lists the USB connection as `device`, install the APK.

   ```sh
   adb devices -l
   adb -d install -r "kodiapp-arm64-v8a-release.apk"
   ```

   If more than one USB device is connected, replace `-d` with `-s SERIAL` using the serial shown by `adb devices -l`.

[NVIDIA Support — Set up SHIELD for USB ADB](https://nvidia.custhelp.com/app/answers/detail/a_id/4367) · [Android Developers — Install an APK with ADB](https://developer.android.com/tools/adb)

## USB ports and cables

- **SHIELD with a dedicated Micro-USB PC port**, including the 2015 models and the older 500 GB Pro, uses that port with a Micro-USB data cable.
- **SHIELD with USB-A PC connection**, including the 2017 16 GB model and 2019 Pro, uses a USB-A to USB-A data cable. Use the SHIELD USB-A port **farthest from HDMI**, and enable USB file transfer or USB debugging for the method above before plugging in the cable. Turn that setting off when you want to use the port again for storage or other peripherals.

[NVIDIA's USB port guide](https://nvidia.custhelp.com/app/answers/detail/a_id/4337) · [NVIDIA's MTP and ADB instructions](https://nvidia.custhelp.com/app/answers/detail/a_id/4367)

## Launch and update

Open **Kodi Tegra** from the SHIELD apps list. During playback, enable **Advanced upscaler** in Kodi's video settings. See [Recommended settings](../README.md#recommended-settings-hdmi-20--18-gbps) for the display and refresh-rate options.

To update, use the same installation method with a newer APK signed with the same key. `adb install -r` keeps the app's data. If Android reports a signing-key mismatch, use the APK signed with the original key or back up Kodi Tegra's settings and library before uninstalling it. Uninstalling clears the app's data.

[NVIDIA SHIELD TV Pro User Guide — Apps and Games (section 5)](https://www.nvidia.com/en-us/shield/support/shield-tv-pro/#:~:text=Apps%20and%20Games) · [Android Developers — APK signing and updates](https://developer.android.com/studio/publish/app-signing)
